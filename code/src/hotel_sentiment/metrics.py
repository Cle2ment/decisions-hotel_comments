"""评价指标：Accuracy、Macro-F1、分类别召回率、ECE 与逐条耗时汇总。

约定:
- 概率输入为正类（label=1）概率，预测阈值 0.5（``p >= 0.5`` 判为正）。
- ECE 使用 15 个等宽置信度分箱；置信度定义为模型对“所预测类别”的概率，
  即 ``max(p, 1 - p)``。空箱不参与加权。
- 仅依赖 numpy，方便在任何环境（含未装 sklearn 的环境）复算官方口径。
"""

from __future__ import annotations

import numpy as np

DEFAULT_THRESHOLD = 0.5
DEFAULT_N_BINS = 15


def _as_arrays(y_true, prob_positive):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(prob_positive, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"y_true 与 prob_positive 形状不一致: {y.shape} vs {p.shape}")
    if y.size == 0:
        raise ValueError("输入为空")
    bad = set(np.unique(y).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"y_true 只能为 0/1，发现: {sorted(bad)}")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("prob_positive 必须位于 [0, 1]")
    return y, p


def predict_labels(prob_positive, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """按阈值把正类概率转成 0/1 预测。"""
    p = np.asarray(prob_positive, dtype=float).ravel()
    return (p >= threshold).astype(int)


def accuracy(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=int).ravel()
    pred = np.asarray(y_pred, dtype=int).ravel()
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("y_true 与 y_pred 形状不一致或为空")
    return float((y == pred).mean())


def macro_f1(y_true, y_pred) -> float:
    """二分类 Macro-F1：类别 0 与类别 1 的 F1 算术平均（无该类样本时 F1 记 0）。"""
    y = np.asarray(y_true, dtype=int).ravel()
    pred = np.asarray(y_pred, dtype=int).ravel()
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("y_true 与 y_pred 形状不一致或为空")
    f1s = []
    for cls in (0, 1):
        tp = int(np.sum((pred == cls) & (y == cls)))
        fp = int(np.sum((pred == cls) & (y != cls)))
        fn = int(np.sum((pred != cls) & (y == cls)))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
    return float(np.mean(f1s))


def per_class_recall(y_true, y_pred) -> dict[str, float]:
    """返回负向（label=0）与正向（label=1）召回率；无该类样本时为 None。"""
    y = np.asarray(y_true, dtype=int).ravel()
    pred = np.asarray(y_pred, dtype=int).ravel()
    if y.shape != pred.shape or y.size == 0:
        raise ValueError("y_true 与 y_pred 形状不一致或为空")

    def _recall(cls: int):
        support = int(np.sum(y == cls))
        if support == 0:
            return None
        return float(np.sum((pred == cls) & (y == cls)) / support)

    return {
        "negative_recall": _recall(0),
        "positive_recall": _recall(1),
        "negative_support": int(np.sum(y == 0)),
        "positive_support": int(np.sum(y == 1)),
    }


def expected_calibration_error(
    y_true,
    prob_positive,
    n_bins: int = DEFAULT_N_BINS,
    threshold: float = DEFAULT_THRESHOLD,
) -> float:
    """预测类别置信度的等宽分箱 ECE。

    置信度 = 模型对预测类别的概率 = ``max(p, 1 - p)``，取值范围 [0.5, 1]；
    分箱把 [0, 1] 均分为 ``n_bins`` 个左闭右开区间（最后一箱含 1.0），
    置信度落在哪个区间就计入哪个箱，空箱跳过。ECE 为各箱
    ``|acc - conf|`` 按箱内样本数加权的平均。
    """
    if n_bins < 1:
        raise ValueError("n_bins 必须 >= 1")
    y, p = _as_arrays(y_true, prob_positive)
    pred = predict_labels(p, threshold)
    confidence = np.maximum(p, 1.0 - p)
    correct = (pred == y).astype(float)
    bin_idx = np.minimum((confidence * n_bins).astype(int), n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / y.size) * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def latency_summary(latency_ms) -> dict:
    """逐条耗时（毫秒）汇总：count/mean/std/min/median/p95/max。"""
    arr = np.asarray(latency_ms, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("latency_ms 为空")
    if np.any(arr < 0):
        raise ValueError("latency_ms 不能为负")
    return {
        "count": int(arr.size),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
    }


def compute_metrics(
    y_true,
    prob_positive,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = DEFAULT_N_BINS,
    latency_ms=None,
) -> dict:
    """一次性计算全部指标，返回可 JSON 序列化的 dict。"""
    y, p = _as_arrays(y_true, prob_positive)
    pred = predict_labels(p, threshold)
    recalls = per_class_recall(y, pred)
    result = {
        "n_samples": int(y.size),
        "threshold": threshold,
        "accuracy": accuracy(y, pred),
        "macro_f1": macro_f1(y, pred),
        "negative_recall": recalls["negative_recall"],
        "positive_recall": recalls["positive_recall"],
        "negative_support": recalls["negative_support"],
        "positive_support": recalls["positive_support"],
        "ece": expected_calibration_error(y, p, n_bins=n_bins, threshold=threshold),
        "ece_n_bins": n_bins,
    }
    if latency_ms is not None:
        result["latency"] = latency_summary(latency_ms)
    return result
