"""冻结编码器、只训练二分类决策头的训练循环。

复用 laya.train 的原生 item 构建 / collate / 损失工具，保证训练与推理的
输入管线完全一致；与原生 ``laya.train.finetune`` 的差别在于：
按验证集 Macro-F1 选择最佳决策头，并在验证集上拟合温度（项目规则要求，
原生实现只用训练集切片的校准且不做验证集选优）。
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from laya.common import collate_items
from laya.train import encode_item, encode_state, make_item, soft_ce_loss, to_internal

from .calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_option_average_temperature,
    fit_temperature,
    option_average_probability,
    save_temperature,
)
from .metrics import expected_calibration_error as binary_expected_calibration_error
from .metrics import predict_labels
from .modeling import (
    ANSWER_TO_LABEL,
    MAX_LEN,
    SENTIMENT_QUESTION,
    encoder_fingerprint,
    freeze_encoder,
    head_state_dict,
    load_head_state,
    save_head,
    verify_encoder_frozen,
)
from .prompting import (
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    build_question_items,
    positive_column,
)

_N_OPTIONS = 2  # [positive, negative]


@dataclass
class TrainConfig:
    """训练超参；micro_batch 固定 1~2，max_len 固定 512，不自行偏离。"""

    epochs: int = 3
    micro_batch: int = 1
    grad_accum: int = 32
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 13
    max_len: int = MAX_LEN
    head_max_len: int | None = None  # None 时用 checkpoint 自带值
    amp: bool = False  # 先验证 FP32
    log_every: int = 100
    negative_loss_weight: float = 1.0  # 负类样本损失权重；1.0 = 与既有行为完全一致
    lr_schedule: str = "cosine"  # "cosine"（原行为）| "constant"
    early_stop_patience: int = 0  # 0 = 不早停（原行为）；>0 时按验证 Macro-F1 早停
    early_stop_min_epochs: int = 10  # 至少完成该轮数后才允许 patience 触发停止
    shuffle_options: bool = False  # True 时训练期随机 current/reversed 两种选项顺序

    def validate(self) -> None:
        if self.max_len != MAX_LEN:
            raise ValueError(f"max_len 固定为 {MAX_LEN}，得到 {self.max_len}")
        if self.micro_batch not in (1, 2):
            raise ValueError(f"micro_batch 只允许 1 或 2，得到 {self.micro_batch}")
        if self.epochs < 1 or self.grad_accum < 1:
            raise ValueError("epochs 和 grad_accum 必须为正整数")
        if not (self.negative_loss_weight > 0) or not math.isfinite(
            self.negative_loss_weight
        ):
            raise ValueError(
                f"negative_loss_weight 必须为有限正数，得到 {self.negative_loss_weight}"
            )
        if self.lr_schedule not in ("cosine", "constant"):
            raise ValueError(
                f"lr_schedule 只支持 cosine/constant，得到 {self.lr_schedule!r}"
            )
        if (
            isinstance(self.early_stop_patience, bool)
            or self.early_stop_patience < 0
            or isinstance(self.early_stop_min_epochs, bool)
            or self.early_stop_min_epochs < 1
        ):
            raise ValueError(
                "early_stop_patience 必须 >=0，early_stop_min_epochs 必须 >=1"
            )
        if not isinstance(self.shuffle_options, bool):
            raise TypeError("shuffle_options 必须为 bool")


def rotation_order(n: int, seed: int, epoch: int) -> tuple[list[int], list[bool]]:
    """按 (seed, epoch) 确定性派生训练顺序与每样本的选项顺序变体。

    返回 ``(order, reversed_flags)``：``order`` 是进入训练的样本下标序列；
    ``reversed_flags[i]`` 为 True 表示下标 i 的样本本 epoch 用 reversed 问题。
    同一 (seed, epoch) 结果完全一致，可复现；不同 epoch 派生不同 RNG。
    """
    rng = random.Random(seed * 100003 + epoch)
    reversed_flags = [rng.random() < 0.5 for _ in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    return order, reversed_flags


def build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainConfig, total_updates: int
):
    """按 config.lr_schedule 构建调度器；cosine 与原实现逐位一致。"""
    if config.lr_schedule == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates, eta_min=1e-6
    )


def should_early_stop(
    completed_epochs: int, epochs_since_best: int, patience: int, min_epochs: int
) -> bool:
    """早停判定：patience=0 永不停止；至少完成 min_epochs 轮后才允许停止。

    min_epochs 防止训练仍在上升期时被 patience 过早截断（如第 6 轮仍在新高）。
    """
    if patience <= 0:
        return False
    return completed_epochs >= min_epochs and epochs_since_best >= patience


_LAYA_MASKED = -1e4  # 与 laya.train.soft_ce_loss 的屏蔽值一致


def weighted_soft_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    negative_loss_weight: float = 1.0,
) -> torch.Tensor:
    """按样本加权的软交叉熵；权重 1.0 时与 laya 原生 soft_ce_loss 完全一致。

    逐样本损失与原生相同（``-(target * logp * mask).sum(-1)``，logp 用同一
    -1e4 屏蔽）；样本权重 = 1 + (w-1) * target[option1=negative]，即只有
    负类样本的损失项被乘上 w。归一化固定除以样本数 N（不是权重和）：
    梯度尺度明确为 ∂loss/∂per_i = w_i/N——负类样本梯度恒为未加权的 w 倍。
    若除以权重和，micro_batch=1 时 w_i/Σw ≡ 1，加权会完全失效
    （实测 w=1.25 与未加权逐位一致），故不采用。
    """
    if negative_loss_weight == 1.0:
        return soft_ce_loss(logits, target, mask)
    logp = torch.log_softmax(logits.masked_fill(~mask, _LAYA_MASKED), -1)
    per_sample = -(target * logp * mask).sum(-1)
    weight = 1.0 + (negative_loss_weight - 1.0) * target[:, 1]
    return (per_sample * weight).sum() / per_sample.numel()


def calibrate_dual_order(
    prob_positive_current: np.ndarray,
    prob_positive_reversed: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """双顺序平均口径的联合温度校准（shuffle_options=True 专用，纯函数可测）。

    输入是 T=1.0 下的原始 prob_positive（current/reversed 各自 sigmoid），
    以 ``source_temperature=1.0`` 调用 ``fit_option_average_temperature`` 拟合
    联合 T，再用 ``option_average_probability`` 计算最终平均概率。返回
    temperature / calibrated_val_macro_f1 / val_ece_15bins（平均概率、core
    二元口径）/ single_order_val_macro_f1（current 顺序原始概率、阈值 0.5）。
    """
    temperature = fit_option_average_temperature(
        prob_positive_current,
        prob_positive_reversed,
        labels,
        source_temperature=1.0,
    )
    p_avg = option_average_probability(
        prob_positive_current, prob_positive_reversed, 1.0, temperature
    )
    y = np.asarray(labels)
    return {
        "temperature": temperature,
        "calibrated_val_macro_f1": macro_f1(y, predict_labels(p_avg)),
        "val_ece_15bins": binary_expected_calibration_error(y, p_avg),
        "single_order_val_macro_f1": macro_f1(
            y, predict_labels(np.asarray(prob_positive_current, dtype=np.float64))
        ),
        "probs_avg": p_avg,
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """二分类 Macro-F1（不依赖 sklearn，便于核对）。"""
    f1s = []
    for cls in (0, 1):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(sum(f1s) / len(f1s))


def build_items(
    tok, reviews: list[str], labels: list[int], max_len: int, head_max_len: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把 (review, label) 列表编码为 laya 训练 item；选项顺序固定 [positive, negative]。"""
    q = to_internal("sentiment", SENTIMENT_QUESTION)
    items, skipped = [], {"empty_text": 0, "invalid": 0}
    for review, label in zip(reviews, labels):
        if not isinstance(review, str) or not review.strip():
            skipped["empty_text"] += 1
            continue
        target = [1.0, 0.0] if int(label) == 1 else [0.0, 1.0]
        state_ids = encode_state(tok, review, max_len)
        item, _reason = make_item(tok, q, target, state_ids, head_max_len, max_len)
        if item is None:
            skipped["invalid"] += 1
            continue
        items.append(item)
    return items, skipped


def load_split_csv(path: str | Path) -> tuple[list[str], list[int]]:
    """读取 id,review,label 划分文件。"""
    df = pd.read_csv(path)
    missing = {"review", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {sorted(missing)}")
    return df["review"].tolist(), df["label"].astype(int).tolist()


@torch.no_grad()
def compute_logits(
    model,
    tok,
    items: list[dict[str, Any]],
    device: torch.device,
    max_len: int,
    head_max_len: int,
    batch_size: int = 8,
) -> np.ndarray:
    """按 canonical 选项顺序前向，返回 (N, 2) logits。"""
    model.eval()
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = collate_items(
            [[encode_item(tok, it, max_len, head_max_len) for it in chunk]],
            tok.pad_token_id,
        )
        logits, _ = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["marker_pos"].to(device),
            batch["marker_mask"].to(device),
            batch["qtype"].to(device),
        )
        out.append(logits[:, :_N_OPTIONS].float().cpu().numpy())
    return np.concatenate(out, axis=0)


def train_head(
    agent, train_rows, val_rows, config: TrainConfig, out_dir: str | Path
) -> dict[str, Any]:
    """训练决策头：记录损失，按验证集 Macro-F1 选最佳头，验证集温度校准，保存产物。"""
    config.validate()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tok = agent.model, agent.tok
    device = (
        agent.device
        if isinstance(agent.device, torch.device)
        else torch.device(agent.device)
    )
    head_max_len = config.head_max_len or agent.cfg.get("head_max_len", 192)

    counts = freeze_encoder(model)
    verify_encoder_frozen(model)
    fp_before = encoder_fingerprint(model)

    train_reviews, train_labels = train_rows
    val_reviews, val_labels = val_rows
    # 训练项：默认单变体（current）；shuffle_options=True 时构建 current/reversed
    # 两个变体（target 按选项 key 映射，复用 prompting.build_question_items）。
    variant_items: dict[str, list[dict[str, Any]]] | None = None
    if config.shuffle_options:
        cur_items, valid_cur, skip_cur = build_question_items(
            tok,
            train_reviews,
            train_labels,
            QUESTION_CURRENT,
            config.max_len,
            head_max_len,
        )
        rev_items, valid_rev, _skip_rev = build_question_items(
            tok,
            train_reviews,
            train_labels,
            QUESTION_CURRENT_REVERSED,
            config.max_len,
            head_max_len,
        )
        if [v["index"] for v in valid_cur] != [v["index"] for v in valid_rev]:
            raise RuntimeError("current/reversed 变体编码结果不对齐")
        variant_items = {"current": cur_items, "current_reversed": rev_items}
        train_skipped = skip_cur
        n_train_samples = len(cur_items)
    else:
        train_items, train_skipped = build_items(
            tok, train_reviews, train_labels, config.max_len, head_max_len
        )
        n_train_samples = len(train_items)
    val_items, val_skipped = build_items(
        tok, val_reviews, val_labels, config.max_len, head_max_len
    )
    if not n_train_samples or not val_items:
        raise ValueError(
            f"训练/验证 item 为空: train={n_train_samples}, val={len(val_items)}"
        )
    y_val = np.array([1 if it["target"][0] == 1.0 else 0 for it in val_items])
    y_val_opt = 1 - y_val  # 选项索引空间：option0=positive, option1=negative

    params = [
        p
        for n, p in model.named_parameters()
        if not n.startswith("encoder.") and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        params, lr=config.head_lr, weight_decay=config.weight_decay
    )
    steps_per_epoch = math.ceil(n_train_samples / config.micro_batch)
    total_updates = math.ceil(steps_per_epoch / config.grad_accum) * config.epochs
    scheduler = build_scheduler(optimizer, config, total_updates)

    torch.manual_seed(config.seed)
    model.to(device).train()
    model.encoder.eval()  # 冻结编码器是固定特征提取器，关掉其 dropout

    step_losses: list[float] = []
    epoch_losses: list[float] = []
    val_history: list[dict[str, Any]] = []
    variant_stats: list[dict[str, int]] = []
    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    stop_reason = "max_epochs"

    for epoch in range(config.epochs):
        model.train()
        model.encoder.eval()  # 冻结编码器保持 eval（无 dropout 噪声）
        if variant_items is not None:
            # 每 epoch 由 (seed, epoch) 确定性派生：先给每样本选 current/reversed，
            # 再用同一 RNG 派生的序列 shuffle 样本顺序；target 已按选项 key 映射。
            order, reversed_flags = rotation_order(n_train_samples, config.seed, epoch)
            cur, rev = variant_items["current"], variant_items["current_reversed"]
            epoch_items = [
                rev[i] if f else cur[i] for i, f in zip(order, reversed_flags)
            ]
            variant_stats.append(
                {
                    "epoch": epoch + 1,
                    "current": int(sum(1 for f in reversed_flags if not f)),
                    "current_reversed": int(sum(reversed_flags)),
                }
            )
        else:
            epoch_items = None
            order = list(range(len(train_items)))
            random.Random(config.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        for step, start in enumerate(range(0, len(order), config.micro_batch)):
            if epoch_items is not None:
                chunk = epoch_items[start : start + config.micro_batch]
            else:
                chunk = [
                    train_items[i] for i in order[start : start + config.micro_batch]
                ]
            batch = collate_items(
                [[encode_item(tok, it, config.max_len, head_max_len) for it in chunk]],
                tok.pad_token_id,
            )
            logits, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["marker_pos"].to(device),
                batch["marker_mask"].to(device),
                batch["qtype"].to(device),
                detach_encoder=True,
            )
            loss = weighted_soft_ce_loss(
                logits.float(),
                batch["target"].to(device),
                batch["marker_mask"].to(device),
                negative_loss_weight=config.negative_loss_weight,
            )
            window_start = (step // config.grad_accum) * config.grad_accum
            window_size = min(config.grad_accum, steps_per_epoch - window_start)
            (loss / window_size).backward()
            step_losses.append(loss.item())
            if (step + 1) % config.grad_accum == 0 or start + config.micro_batch >= len(
                order
            ):
                torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if config.log_every and (step + 1) % config.log_every == 0:
                print(
                    f"epoch {epoch + 1}/{config.epochs} step {step + 1}/{steps_per_epoch} "
                    f"loss {loss.item():.4f}",
                    flush=True,
                )

        epoch_loss = float(np.mean(step_losses[-steps_per_epoch:]))
        epoch_losses.append(epoch_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        val_logits = compute_logits(
            model, tok, val_items, device, config.max_len, head_max_len
        )
        pred_label = 1 - val_logits.argmax(axis=-1)  # 选项索引 -> 标签空间
        val_f1 = macro_f1(y_val, pred_label)
        val_acc = float((pred_label == y_val).mean())
        val_history.append(
            {
                "epoch": epoch + 1,
                "train_loss": epoch_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "lr": current_lr,
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )
        print(
            f"epoch {epoch + 1}/{config.epochs} mean loss {epoch_loss:.4f} "
            f"val Macro-F1 {val_f1:.4f} val Acc {val_acc:.4f} lr {current_lr:.2e}",
            flush=True,
        )
        if val_f1 > best["macro_f1"]:
            best = {
                "macro_f1": val_f1,
                "epoch": epoch + 1,
                "state": head_state_dict(model),
            }
        epochs_since_best = (epoch + 1) - best["epoch"]
        if should_early_stop(
            completed_epochs=epoch + 1,
            epochs_since_best=epochs_since_best,
            patience=config.early_stop_patience,
            min_epochs=config.early_stop_min_epochs,
        ):
            stop_reason = "early_stop_patience"
            print(
                f"early stop at epoch {epoch + 1}: best epoch {best['epoch']}, "
                f"patience {config.early_stop_patience} exhausted",
                flush=True,
            )
            break

    # 恢复验证集 Macro-F1 最佳的决策头
    assert best["state"] is not None
    load_head_state(model, best["state"])
    verify_encoder_frozen(model)
    fp_after = encoder_fingerprint(model)
    if fp_before != fp_after:
        raise RuntimeError("训练前后编码器指纹不一致，冻结失效！")

    # 验证集温度校准（不用测试集）。best epoch 选择始终基于 current 顺序
    # Macro-F1（训练循环内），此处只做校准与最终指标，不影响选优规则。
    val_logits = compute_logits(
        model, tok, val_items, device, config.max_len, head_max_len
    )
    if config.shuffle_options:
        # 双顺序联合校准：current/reversed 各自 sigmoid 后取平均的口径。
        val_cur_items, valid_cur_v, _ = build_question_items(
            tok, val_reviews, val_labels, QUESTION_CURRENT, config.max_len, head_max_len
        )
        val_rev_items, valid_rev_v, _ = build_question_items(
            tok,
            val_reviews,
            val_labels,
            QUESTION_CURRENT_REVERSED,
            config.max_len,
            head_max_len,
        )
        idx_cur = [v["index"] for v in valid_cur_v]
        idx_rev = [v["index"] for v in valid_rev_v]
        if idx_cur != idx_rev or len(idx_cur) != len(val_items):
            raise RuntimeError("validation current/reversed 变体索引不对齐")
        # y_val 对齐校验：current 的 target[0]=1 ⇔ label=1；reversed 镜像
        for it, it_rev, y in zip(val_cur_items, val_rev_items, y_val):
            if (it["target"][0] == 1.0) != (y == 1):
                raise RuntimeError("current 顺序 target 与 y_val 不对齐")
            if (it_rev["target"][1] == 1.0) != (y == 1):
                raise RuntimeError("reversed 顺序 target 与 y_val 不对齐")
        logits_cur = compute_logits(
            model, tok, val_cur_items, device, config.max_len, head_max_len
        )
        logits_rev = compute_logits(
            model, tok, val_rev_items, device, config.max_len, head_max_len
        )
        # 原始概率（T=1.0）：正类列按问题变体的 key 查，不硬编码
        pp_cur = apply_temperature(logits_cur, 1.0)[
            :, positive_column(QUESTION_CURRENT)
        ]
        pp_rev = apply_temperature(logits_rev, 1.0)[
            :, positive_column(QUESTION_CURRENT_REVERSED)
        ]
        dual = calibrate_dual_order(pp_cur, pp_rev, y_val)
        temperature = dual["temperature"]
        calibrated_f1 = dual["calibrated_val_macro_f1"]
        ece = dual["val_ece_15bins"]
        single_order_f1 = dual["single_order_val_macro_f1"]
        dual_order_calibration = {
            "source_temperature": 1.0,
            "scope": "validation",
            "note": (
                "推理口径 inference_option_order=average_current_reversed："
                "current/reversed 各自 sigmoid(z/T) 后取平均概率，阈值 0.5；"
                "temperature.json 即联合 T。best epoch 选择仍为 current 顺序 Macro-F1。"
            ),
        }
    else:
        temperature = fit_temperature(val_logits, y_val_opt)
        val_probs = apply_temperature(val_logits, temperature)
        calibrated_f1 = macro_f1(y_val, 1 - val_probs.argmax(axis=-1))
        ece = expected_calibration_error(val_probs, y_val_opt, n_bins=15)
        single_order_f1 = None
        dual_order_calibration = None

    run_config = {
        "model_id": agent.model_id,
        "revision": agent.revision,
        "question": SENTIMENT_QUESTION,
        "max_len": config.max_len,
        "head_max_len": head_max_len,
        "train_config": asdict(config),
        "param_counts": counts,
        "encoder_fingerprint": fp_before,
        "best_epoch": best["epoch"],
        "answer_to_label": ANSWER_TO_LABEL,
        "inference_option_order": (
            "average_current_reversed" if config.shuffle_options else "current"
        ),
        "decision_threshold": 0.5,
    }
    if dual_order_calibration is not None:
        run_config["dual_order_calibration"] = dual_order_calibration
    save_head(model, run_config, out)
    save_temperature(temperature, out / "temperature.json")
    history = {
        "step_losses": step_losses,
        "epoch_losses": epoch_losses,
        "val_history": val_history,
        "train_skipped": train_skipped,
        "val_skipped": val_skipped,
        "n_train": n_train_samples,
        "n_val": len(val_items),
        "stopped_epoch": len(epoch_losses),
        "stop_reason": stop_reason,
        "lr_schedule": config.lr_schedule,
        "early_stop_patience": config.early_stop_patience,
        "early_stop_min_epochs": config.early_stop_min_epochs,
        "shuffle_options": config.shuffle_options,
        "variant_stats": variant_stats,
    }
    with open(out / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False)

    summary = {
        "out_dir": str(out),
        "n_train": n_train_samples,
        "n_val": len(val_items),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["macro_f1"],
        "negative_loss_weight": config.negative_loss_weight,
        "lr_schedule": config.lr_schedule,
        "shuffle_options": config.shuffle_options,
        "stopped_epoch": len(epoch_losses),
        "stop_reason": stop_reason,
        "calibrated_val_macro_f1": calibrated_f1,
        "val_ece_15bins": ece,
        "temperature": temperature,
        "single_order_val_macro_f1": single_order_f1,
        "inference_option_order": run_config["inference_option_order"],
        "encoder_fingerprint": fp_before,
        "param_counts": counts,
    }
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
