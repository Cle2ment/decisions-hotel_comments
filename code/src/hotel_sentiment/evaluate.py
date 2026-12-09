"""统一评测：已保存决策头 + 温度，对划分 CSV 逐条 batch=1 推理并计算指标。

指标一律调用 core 的 ``hotel_sentiment.metrics.compute_metrics``
（Accuracy / Macro-F1 / 两类召回率 / 15 等宽箱 ECE / 耗时汇总），
本模块不复制任何指标实现。
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from laya.common import collate_items
from laya.train import encode_item, encode_state, make_item, to_internal

from .calibration import apply_temperature
from .metrics import compute_metrics, predict_labels
from .modeling import SENTIMENT_QUESTION
from .predict import FALLBACK_PROB_POSITIVE, fallback_mask, read_prediction_input

ROW_COLUMNS = [
    "id",
    "review",
    "label",
    "prob_negative",
    "prob_positive",
    "prediction",
    "confidence",
    "correct",
    "latency_ms",
]


def build_row(
    row_id: Any, review: str, label: int, prob_positive: float, latency_ms: float
) -> dict[str, Any]:
    """组装一条逐条结果；prediction 与 metrics.predict_labels 同口径（阈值 0.5）。"""
    pred = int(predict_labels(np.array([prob_positive]))[0])
    return {
        "id": row_id,
        "review": review,
        "label": int(label),
        "prob_negative": round(1.0 - prob_positive, 6),
        "prob_positive": round(float(prob_positive), 6),
        "prediction": pred,
        "confidence": round(max(prob_positive, 1.0 - prob_positive), 6),
        "correct": int(pred == int(label)),
        "latency_ms": round(float(latency_ms), 3),
    }


@torch.no_grad()
def evaluate_rows(
    agent,
    reviews: list[str],
    labels: list[int],
    temperature: float,
    max_len: int,
    head_max_len: int,
    bf16: bool = False,
) -> tuple[np.ndarray, list[float]]:
    """逐条（batch=1）前向，返回 (校准后 prob_positive, 逐条耗时 ms)。

    每条耗时包含 编码 + 前向 + 温度概率；GPU 每条同步。
    bf16=True 时用 CUDA autocast(bfloat16) 前向（权重仍按 FP32 加载）。
    """
    model, tok, device = agent.model, agent.tok, agent.device
    q = to_internal("sentiment", SENTIMENT_QUESTION)
    is_cuda = device.type == "cuda"
    if bf16 and not is_cuda:
        raise ValueError("BF16 对照仅在 CUDA 设备上有意义")
    probs_pos, latencies = [], []
    for review in reviews:
        t0 = time.perf_counter()
        state_ids = encode_state(tok, review, max_len)
        item, reason = make_item(tok, q, [1.0, 0.0], state_ids, head_max_len, max_len)
        if item is None:
            raise ValueError(f"评论无法编码: {reason}: {review[:50]!r}")
        batch = collate_items(
            [[encode_item(tok, item, max_len, head_max_len)]], tok.pad_token_id
        )
        forward_args = (
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["marker_pos"].to(device),
            batch["marker_mask"].to(device),
            batch["qtype"].to(device),
        )
        if bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(*forward_args)
        else:
            logits, _ = model(*forward_args)
        prob = apply_temperature(logits[:, :2].float().cpu().numpy(), temperature)[0, 0]
        if is_cuda:
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)
        probs_pos.append(float(prob))
    return np.array(probs_pos), latencies


def evaluate_split(
    agent,
    run_config: dict,
    temperature: float,
    load_seconds: float,
    split_csv: str | Path,
    out_dir: str | Path,
    split_name: str,
    bf16: bool = False,
) -> dict[str, Any]:
    """评测一个划分，写逐条 CSV 与 metrics.json，返回 metrics dict。

    输入边界与 predict 同口径：review fillna('').astype(str)，空文件/重复 id
    报错；空或纯空白评论不送入模型，走 prob_positive=0.5 的确定性回退
    （prediction=1, confidence=0.5, latency=0.0），计数写入 metadata。
    """
    df = read_prediction_input(split_csv, required=("id", "review", "label"))
    reviews = df["review"].tolist()
    labels = df["label"].astype(int).tolist()

    mask = fallback_mask(reviews)
    prob_pos = np.full(len(reviews), FALLBACK_PROB_POSITIVE, dtype=np.float64)
    latencies = np.zeros(len(reviews), dtype=np.float64)
    nonempty_idx = np.nonzero(~mask)[0]
    if nonempty_idx.size:
        p, ms = evaluate_rows(
            agent,
            [reviews[i] for i in nonempty_idx],
            [labels[i] for i in nonempty_idx],
            temperature,
            max_len=run_config["max_len"],
            head_max_len=run_config["head_max_len"],
            bf16=bf16,
        )
        prob_pos[nonempty_idx] = p
        latencies[nonempty_idx] = ms
    rows = [
        build_row(rid, rev, lab, p, ms)
        for rid, rev, lab, p, ms in zip(df["id"], reviews, labels, prob_pos, latencies)
    ]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"{split_name}_predictions.csv"
    pd.DataFrame(rows, columns=ROW_COLUMNS).to_csv(pred_path, index=False)

    metrics = compute_metrics(labels, prob_pos, latency_ms=latencies)
    metrics["metadata"] = {
        "split": split_name,
        "split_csv": str(split_csv),
        "model_id": run_config["model_id"],
        "revision": run_config["revision"],
        "run_dir": str(run_config.get("run_dir", "")),
        "head": "head.pt（Laya 原生决策头，编码器冻结）",
        "calibration": f"temperature_scaling_on_validation (T={temperature:.6f})",
        "max_len": run_config["max_len"],
        "head_max_len": run_config["head_max_len"],
        "batch_size": 1,
        "precision": "bf16_autocast" if bf16 else "fp32",
        "latency_scope": "编码+前向+温度概率，GPU 每条同步；模型加载单列；回退行 latency=0",
        "empty_review_fallback_count": int(mask.sum()),
        "empty_review_fallback": "prob_positive=0.5 → prediction=1, confidence=0.5（无文本证据，不送模型）",
        "load_seconds": round(load_seconds, 2),
        "device": str(agent.device),
        "python": platform.python_version(),
        "encoder_fingerprint": run_config.get("encoder_fingerprint"),
        "predictions_csv": str(pred_path),
    }
    with open(out / f"{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics
