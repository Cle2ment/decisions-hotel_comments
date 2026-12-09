"""统一评测：已保存决策头 + 温度，对划分 CSV 逐条 batch=1 推理并计算指标。

指标一律调用 core 的 ``hotel_sentiment.metrics.compute_metrics``
（Accuracy / Macro-F1 / 两类召回率 / 15 等宽箱 ECE / 耗时汇总），
本模块不复制任何指标实现。

推理配置与 predict 同口径（从 run config 读取，见
``predict.resolve_inference_options``）：``inference_option_order`` 为
``average_current_reversed`` 时每条非空评论分别用 current 与 current_reversed
问题各前向一次，同一温度各自 softmax 后对正类概率取算术平均，耗时包含两次
前向；``decision_threshold``（默认 0.5）为逐条 prediction 与指标计算共用的
判定阈值，缺省时与既有行为逐位一致。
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
from .metrics import DEFAULT_THRESHOLD, compute_metrics, predict_labels
from .modeling import SENTIMENT_QUESTION
from .predict import (
    DEFAULT_DECISION_THRESHOLD,
    FALLBACK_PROB_POSITIVE,
    OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    OPTION_ORDER_CURRENT,
    fallback_mask,
    read_prediction_input,
    resolve_inference_options,
    validate_decision_threshold,
    validate_option_order,
)
from .prompting import QUESTION_CURRENT_REVERSED, positive_column, target_for_label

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
    row_id: Any,
    review: str,
    label: int,
    prob_positive: float,
    latency_ms: float,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """组装一条逐条结果；prediction 与 metrics.predict_labels 同口径。

    threshold 缺省 0.5（与既有行为一致）；传入 run config 的
    decision_threshold 时为预测/评测共用的判定阈值。
    """
    pred = int(predict_labels(np.array([prob_positive]), threshold)[0])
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
    option_order: str = OPTION_ORDER_CURRENT,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> tuple[np.ndarray, list[float]]:
    """逐条（batch=1）前向，返回 (校准后 prob_positive, 逐条耗时 ms)。

    每条耗时包含 编码 + 前向 + 温度概率；GPU 每条同步。
    bf16=True 时用 CUDA autocast(bfloat16) 前向（权重仍按 FP32 加载）。
    option_order="average_current_reversed" 时每条评论分别用 current 与
    current_reversed 问题各前向一次（target 按选项 key 映射，不影响前向），
    同一温度各自 softmax 后对正类概率取算术平均；耗时包含两次前向。
    decision_threshold 不改变本函数返回的概率，仅做与 predict 同口径的
    范围校验（阈值判定由 evaluate_split 的 build_row / 指标计算统一执行）。
    """
    validate_option_order(option_order)
    validate_decision_threshold(decision_threshold)
    model, tok, device = agent.model, agent.tok, agent.device
    q = to_internal("sentiment", SENTIMENT_QUESTION)
    is_cuda = device.type == "cuda"
    if bf16 and not is_cuda:
        raise ValueError("BF16 对照仅在 CUDA 设备上有意义")
    dual = option_order == OPTION_ORDER_AVERAGE_CURRENT_REVERSED
    if dual:
        q_reversed = to_internal("sentiment", QUESTION_CURRENT_REVERSED)
        target_reversed = target_for_label(QUESTION_CURRENT_REVERSED, 1)
        pos_col_reversed = positive_column(QUESTION_CURRENT_REVERSED)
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
        if dual:
            item_rev, reason_rev = make_item(
                tok, q_reversed, target_reversed, state_ids, head_max_len, max_len
            )
            if item_rev is None:
                raise ValueError(f"评论无法编码: {reason_rev}: {review[:50]!r}")
            batch_rev = collate_items(
                [[encode_item(tok, item_rev, max_len, head_max_len)]],
                tok.pad_token_id,
            )
            forward_args_rev = (
                batch_rev["input_ids"].to(device),
                batch_rev["attention_mask"].to(device),
                batch_rev["marker_pos"].to(device),
                batch_rev["marker_mask"].to(device),
                batch_rev["qtype"].to(device),
            )
        if bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(*forward_args)
                if dual:
                    logits_rev, _ = model(*forward_args_rev)
        else:
            logits, _ = model(*forward_args)
            if dual:
                logits_rev, _ = model(*forward_args_rev)
        prob = apply_temperature(logits[:, :2].float().cpu().numpy(), temperature)[0, 0]
        if dual:
            prob_reversed = apply_temperature(
                logits_rev[:, :2].float().cpu().numpy(), temperature
            )[0, pos_col_reversed]
            prob = (prob + prob_reversed) / 2.0  # 正类概率算术平均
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
    （confidence=0.5, latency=0.0；prediction 按 decision_threshold 判定），
    计数写入 metadata。推理配置（inference_option_order / decision_threshold）
    从 run config 读取，缺省 current / 0.5，行为与既有口径逐位一致。
    """
    df = read_prediction_input(split_csv, required=("id", "review", "label"))
    reviews = df["review"].tolist()
    labels = df["label"].astype(int).tolist()
    option_order, decision_threshold = resolve_inference_options(run_config)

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
            option_order=option_order,
            decision_threshold=decision_threshold,
        )
        prob_pos[nonempty_idx] = p
        latencies[nonempty_idx] = ms
    rows = [
        build_row(rid, rev, lab, p, ms, threshold=decision_threshold)
        for rid, rev, lab, p, ms in zip(df["id"], reviews, labels, prob_pos, latencies)
    ]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"{split_name}_predictions.csv"
    pd.DataFrame(rows, columns=ROW_COLUMNS).to_csv(pred_path, index=False)

    metrics = compute_metrics(
        labels, prob_pos, threshold=decision_threshold, latency_ms=latencies
    )
    latency_scope = "编码+前向+温度概率，GPU 每条同步；模型加载单列；回退行 latency=0"
    if option_order == OPTION_ORDER_AVERAGE_CURRENT_REVERSED:
        latency_scope = (
            "average_current_reversed：每条评论 current 与 current_reversed "
            "各前向一次（同一温度各自 softmax 后正类概率算术平均），"
            "耗时包含两次前向；" + latency_scope
        )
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
        "inference_option_order": option_order,
        "decision_threshold": decision_threshold,
        "latency_scope": latency_scope,
        "empty_review_fallback_count": int(mask.sum()),
        "empty_review_fallback": (
            "prob_positive=0.5 → prediction 按 decision_threshold 判定, "
            "confidence=0.5（无文本证据，不送模型）"
        ),
        "load_seconds": round(load_seconds, 2),
        "device": str(agent.device),
        "python": platform.python_version(),
        "encoder_fingerprint": run_config.get("encoder_fingerprint"),
        "predictions_csv": str(pred_path),
    }
    with open(out / f"{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics
