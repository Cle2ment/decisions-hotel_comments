"""linear probe 二分类头：在缓存特征上训练的小线性头（PyTorch 实现）。

类别顺序固定 ``[positive, negative]``（与 ``modeling.ANSWER_TO_LABEL`` 一致：
logits 第 0 列 = 正类 = 标签 1）。训练只用 train 特征，按验证集 Macro-F1
选最佳 epoch 并恢复其权重，再在验证集上做温度校准；指标复用
``metrics.compute_metrics``，校准复用 ``calibration.py``，不复制实现。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .calibration import apply_temperature, fit_temperature, save_temperature
from .metrics import compute_metrics, macro_f1

CLASS_NAMES = ("positive", "negative")
N_CLASSES = len(CLASS_NAMES)


@dataclass
class ProbeConfig:
    """linear probe 训练超参；只作用于缓存特征上的小线性头。

    batch_size 与课程约束一致固定为 1~2，不自行偏离。
    """

    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 2
    seed: int = 13

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs 必须为正，得到 {self.epochs}")
        if self.batch_size not in (1, 2):
            raise ValueError(f"batch_size 只允许 1 或 2，得到 {self.batch_size}")
        if not (self.lr > 0 and self.weight_decay >= 0):
            raise ValueError("lr 必须为正，weight_decay 不能为负")


class LinearProbe(nn.Module):
    """单层线性二分类头：features (N, D) -> logits (N, 2)。"""

    def __init__(self, in_dim: int, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _as_tensors(
    x: np.ndarray | torch.Tensor, y: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    feats = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    labels = torch.as_tensor(np.asarray(y), dtype=torch.long).ravel()
    if feats.ndim != 2 or feats.shape[0] != labels.shape[0]:
        raise ValueError(f"特征/标签形状不匹配: {tuple(feats.shape)} vs {labels.shape}")
    if set(torch.unique(labels).tolist()) - {0, 1}:
        raise ValueError("标签只能为 0/1")
    return feats, labels


def _val_logits(
    model: LinearProbe, x: torch.Tensor, batch_size: int = 256
) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            outs.append(model(x[start : start + batch_size]))
    return torch.cat(outs, dim=0)


def train_probe(
    train_x: np.ndarray | torch.Tensor,
    train_y: np.ndarray,
    val_x: np.ndarray | torch.Tensor,
    val_y: np.ndarray,
    config: ProbeConfig,
) -> dict[str, Any]:
    """训练 linear probe：验证集 Macro-F1 选最佳 epoch，验证集温度校准。

    返回 best 权重已恢复的模型、温度、逐 epoch 历史与验证集指标。
    """
    config.validate()
    x_tr, y_tr = _as_tensors(train_x, train_y)
    x_va, y_va = _as_tensors(val_x, val_y)
    if x_tr.shape[1] != x_va.shape[1]:
        raise ValueError(
            f"train/val 特征维度不一致: {x_tr.shape[1]} vs {x_va.shape[1]}"
        )
    # 类别索引空间：列 0 = positive = 标签 1，列 1 = negative = 标签 0。
    cls_tr = 1 - y_tr
    cls_va = 1 - y_va
    y_va_np = y_va.numpy()

    torch.manual_seed(config.seed)
    model = LinearProbe(x_tr.shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"macro_f1": -1.0, "epoch": -1, "state": None}
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(
            len(x_tr), generator=torch.Generator().manual_seed(config.seed + epoch)
        )
        losses: list[float] = []
        for start in range(0, len(order), config.batch_size):
            idx = order[start : start + config.batch_size]
            loss = loss_fn(model(x_tr[idx]), cls_tr[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        pred = 1 - _val_logits(model, x_va).argmax(dim=1).numpy()
        val_f1 = macro_f1(y_va_np, pred)
        val_acc = float((pred == y_va_np).mean())
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
            }
        )
        if val_f1 > best["macro_f1"]:
            best = {
                "macro_f1": val_f1,
                "epoch": epoch + 1,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }

    assert best["state"] is not None
    model.load_state_dict(best["state"])

    val_logits = _val_logits(model, x_va)
    logits_np = val_logits.numpy().astype(np.float64)
    temperature = fit_temperature(logits_np, cls_va.numpy())
    val_probs = apply_temperature(logits_np, temperature)
    prob_positive = val_probs[:, 0]  # 列 0 = positive
    val_metrics = compute_metrics(y_va_np, prob_positive)

    return {
        "model": model,
        "temperature": temperature,
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["macro_f1"],
        "history": history,
        "val_logits": logits_np,
        "val_prob_positive": prob_positive,
        "val_metrics": val_metrics,
        "feature_dim": int(x_tr.shape[1]),
    }


def save_probe_run(
    out_dir: str | Path,
    result: dict[str, Any],
    run_config: dict[str, Any],
    probe_config: ProbeConfig,
) -> dict[str, Path]:
    """保存 probe 权重、配置、温度、历史与摘要（与正式 predict 的 head.pt 区分）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model: LinearProbe = result["model"]
    torch.save(model.state_dict(), out / "probe.pt")
    config_payload = {
        **run_config,
        "probe_config": asdict(probe_config),
        "class_names": list(CLASS_NAMES),
        "feature_dim": result["feature_dim"],
        "best_epoch": result["best_epoch"],
    }
    (out / "config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_temperature(result["temperature"], out / "temperature.json")
    (out / "history.json").write_text(
        json.dumps({"history": result["history"]}, ensure_ascii=False), encoding="utf-8"
    )
    summary = {
        "best_epoch": result["best_epoch"],
        "best_val_macro_f1": result["best_val_macro_f1"],
        "temperature": result["temperature"],
        "val_metrics": result["val_metrics"],
        "feature_dim": result["feature_dim"],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"dir": out, "weights": out / "probe.pt", "config": out / "config.json"}


def load_probe(out_dir: str | Path) -> tuple[LinearProbe, dict[str, Any], float]:
    """加载 save_probe_run 的产物，返回 (model, run_config, temperature)。"""
    out = Path(out_dir)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    model = LinearProbe(int(config["feature_dim"]))
    state = torch.load(out / "probe.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    temperature = json.loads((out / "temperature.json").read_text(encoding="utf-8"))[
        "temperature"
    ]
    return model, config, float(temperature)


def probe_prob_positive(
    model: LinearProbe, x: np.ndarray | torch.Tensor, temperature: float
) -> np.ndarray:
    """对特征计算校准后的正类概率。"""
    feats = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    logits = _val_logits(model, feats).numpy().astype(np.float64)
    return apply_temperature(logits, temperature)[:, 0]


__all__ = [
    "CLASS_NAMES",
    "LinearProbe",
    "ProbeConfig",
    "load_probe",
    "probe_prob_positive",
    "save_probe_run",
    "train_probe",
]
