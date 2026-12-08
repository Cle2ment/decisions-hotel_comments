"""温度缩放概率校准（在验证集上拟合，不用测试集）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

_T_MIN, _T_MAX = 0.05, 50.0


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """最小化 NLL 拟合标量温度 T；logits 形状 (N, K)，labels 为类别索引。"""
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    if z.ndim != 2 or z.shape[0] != y.shape[0]:
        raise ValueError(f"logits/labels 形状不匹配: {z.shape} vs {y.shape}")
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, tolerance_grad=1e-10)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(_T_MIN, _T_MAX)
        loss = torch.nn.functional.cross_entropy(z / t, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(_T_MIN, _T_MAX).item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """按温度缩放 logits 并返回 softmax 概率。"""
    if temperature <= 0:
        raise ValueError(f"温度必须为正，得到 {temperature}")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """等宽分箱 ECE：max 概率置信度与实际正确率的加权差。"""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=-1)
    correct = (probs.argmax(axis=-1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def save_temperature(temperature: float, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"temperature": temperature}, f, indent=2)


def load_temperature(path: str | Path) -> float:
    with open(path, encoding="utf-8") as f:
        return float(json.load(f)["temperature"])
