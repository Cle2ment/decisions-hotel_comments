"""最终报告统计生成器：只读最终保存的预测文件，不训练、不修改模型。

输入（只读）:
- artifacts/final/baseline/test_predictions.csv             baseline（TF-IDF + Logistic）
- artifacts/final/laya_j/evaluation/test_predictions.csv    纯 Laya
- artifacts/final/laya/evaluation/test_predictions.csv      融合（final 主模型，含方向校准）
- artifacts/pilots/gate_validation_probs.csv                validation 原始融合概率 p_fixed
- artifacts/final/laya/evaluation/{validation,test}_metrics.json  final 指标（读取不重算）

内容:
1) 三模型配对统计：Accuracy/Macro-F1/两类召回；Accuracy 与召回用 Wilson 95% CI；
   Macro-F1 用 2000 次同一批索引的配对 bootstrap，输出两两差值与 95% CI；
   无显著差异的比较不得写显著优势（见 significance_note）。
2) ECE 审计：validation 原始融合概率 raw ECE、direction 校准折外（OOF）ECE，
   读取 final validation/test ECE 并解释 in-sample 近零 ECE 不能作为泛化证据；
   test 上 Brier/NLL 与 15 箱可靠性数据。
3) 风险—覆盖：final test prob_positive 按 confidence 降序，coverage∈[1, 0.6] 的
   Accuracy/Macro-F1/两类召回/错误率/FP/FN、随机拒答常数基线与 bootstrap 区间。
4) 类别先验情景分析：test 混淆矩阵重加权到正类先验 50/50、60/40、70/30；
   召回率按真实类别加权、不随先验改变；结果为情景分析，非重新预测。
5) 120 条 MDE：从 776 条 test 有放回抽 120 × 2000 次，绝对 Macro-F1 区间与
   融合-纯Laya、融合-baseline 的配对 Δ 区间、符号比例。
6) 输出 stats JSON/CSV 与 3 张图（可靠性、风险—覆盖、先验敏感性；
   每张同时输出 PNG 600 dpi 与 PDF 矢量），全部来自真实数据。

用法:
    uv run python scripts/build_report_stats.py \
        [--out artifacts/report_assets/stats] [--n-boot 2000] [--seed 42] [--no-figures]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import expected_calibration_error, macro_f1, predict_labels

if TYPE_CHECKING:
    from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]

BASELINE_PRED = ROOT / "artifacts/final/baseline/test_predictions.csv"
LAYA_J_PRED = ROOT / "artifacts/final/laya_j/evaluation/test_predictions.csv"
FUSION_PRED = ROOT / "artifacts/final/laya/evaluation/test_predictions.csv"
GATE_VAL_PROBS = ROOT / "artifacts/pilots/gate_validation_probs.csv"
FUSION_VAL_METRICS = ROOT / "artifacts/final/laya/evaluation/validation_metrics.json"
FUSION_TEST_METRICS = ROOT / "artifacts/final/laya/evaluation/test_metrics.json"

DEFAULT_OUT = ROOT / "artifacts/report_assets/stats"

N_BINS = 15
N_BOOT_DEFAULT = 2000
SEED_DEFAULT = 42
WILSON_Z = 1.959963984540054  # 95% 双侧标准正态分位数
MDE_N_DRAW = 120
COVERAGES = tuple(round(1.0 - 0.05 * i, 2) for i in range(9))  # 1.00 -> 0.60
PRIOR_SCENARIOS = (0.5, 0.6, 0.7)  # 正类先验：正:负 = 50/50、60/40、70/30

MODEL_ORDER = ("fusion", "laya_j", "baseline")
COMPARISONS = (("fusion", "laya_j"), ("fusion", "baseline"), ("laya_j", "baseline"))


# ---------------------------------------------------------------- 基础统计


def _check_binary_pair(y, pred) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).ravel()
    pred = np.asarray(pred, dtype=np.int64).ravel()
    if y.shape != pred.shape or y.size == 0:
        raise ValueError(f"y 与 pred 形状不一致或为空: {y.shape} vs {pred.shape}")
    bad_y = set(np.unique(y).tolist()) - {0, 1}
    bad_p = set(np.unique(pred).tolist()) - {0, 1}
    if bad_y or bad_p:
        raise ValueError(
            f"y/pred 只能为 0/1，发现 y={sorted(bad_y)} pred={sorted(bad_p)}"
        )
    return y, pred


def _as_prob_label(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError(f"y 与 p 形状不一致或为空: {y.shape} vs {p.shape}")
    if set(np.unique(y).tolist()) - {0, 1}:
        raise ValueError("y 只能为 0/1")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p 必须位于 [0, 1]")
    return y, p


def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """比例 k/n 的 Wilson 得分 95% 区间（截断到 [0, 1]）。"""
    if n <= 0:
        raise ValueError(f"n 必须 > 0，得到 {n}")
    if not 0 <= k <= n:
        raise ValueError(f"k 必须位于 [0, n]，得到 k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def brier_score(y, p) -> float:
    """多分类 Brier 的二分类形式：mean((p_positive - y)^2)。"""
    y, p = _as_prob_label(y, p)
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(y, p, eps: float = 1e-12) -> float:
    """二分类 NLL：-mean(y*log(p) + (1-y)*log(1-p))，概率 clip 防 log(0)。"""
    y, p = _as_prob_label(y, p)
    p_c = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def confusion_matrix(y, pred) -> np.ndarray:
    """2x2 混淆矩阵：行 = 真实类别 0/1，列 = 预测类别 0/1。"""
    y, pred = _check_binary_pair(y, pred)
    cm = np.zeros((2, 2), dtype=np.int64)
    for t in (0, 1):
        for p in (0, 1):
            cm[t, p] = int(np.sum((y == t) & (pred == p)))
    return cm


# ---------------------------------------------------------------- 批量（bootstrap）


def bootstrap_indices(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) 有放回重采样索引矩阵。"""
    if n <= 0 or n_boot <= 0:
        raise ValueError(f"n/n_boot 必须 > 0，得到 n={n}, n_boot={n_boot}")
    return rng.integers(0, n, size=(n_boot, n))


def macro_f1_batch(y_b: np.ndarray, pred_b: np.ndarray) -> np.ndarray:
    """向量化 Macro-F1：(B, n) 数组 → (B,)。

    行内缺某类样本时该类 F1 记 0，与 metrics.macro_f1 口径一致。
    """
    y_b = np.asarray(y_b, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    if y_b.ndim != 2 or y_b.shape != pred_b.shape:
        raise ValueError(f"输入应为同形状 (B, n) 数组: {y_b.shape} vs {pred_b.shape}")
    f1s = []
    for cls in (0, 1):
        tp = np.sum((pred_b == cls) & (y_b == cls), axis=1).astype(np.float64)
        fp = np.sum((pred_b == cls) & (y_b != cls), axis=1).astype(np.float64)
        fn = np.sum((pred_b != cls) & (y_b == cls), axis=1).astype(np.float64)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        denom = prec + rec
        f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
        f1s.append(f1)
    return 0.5 * (f1s[0] + f1s[1])


def accuracy_batch(y_b: np.ndarray, pred_b: np.ndarray) -> np.ndarray:
    """(B, n) 数组 → 逐行 Accuracy。"""
    return np.mean(np.asarray(y_b) == np.asarray(pred_b), axis=1).astype(np.float64)


def recall_batch(y_b: np.ndarray, pred_b: np.ndarray, cls: int) -> np.ndarray:
    """(B, n) 数组 → 逐行类别召回；行内无该类样本时记 NaN。"""
    support = np.sum(np.asarray(y_b) == cls, axis=1).astype(np.float64)
    hit = np.sum((np.asarray(pred_b) == cls) & (np.asarray(y_b) == cls), axis=1).astype(
        np.float64
    )
    return np.divide(hit, support, out=np.full_like(support, np.nan), where=support > 0)


def ece_batch(y_b: np.ndarray, p_b: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """与 metrics.expected_calibration_error 同口径的逐行 ECE（空箱跳过）。"""
    y_b = np.asarray(y_b, dtype=np.int64)
    p_b = np.asarray(p_b, dtype=np.float64)
    if y_b.ndim != 2 or y_b.shape != p_b.shape:
        raise ValueError(f"输入应为同形状 (B, n) 数组: {y_b.shape} vs {p_b.shape}")
    if n_bins < 1:
        raise ValueError("n_bins 必须 >= 1")
    n = y_b.shape[1]
    pred_b = (p_b >= 0.5).astype(np.int64)
    conf = np.maximum(p_b, 1.0 - p_b)
    correct = (pred_b == y_b).astype(np.float64)
    bin_idx = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    ece = np.zeros(y_b.shape[0], dtype=np.float64)
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = mask.sum(axis=1).astype(np.float64)
        valid = cnt > 0
        acc = np.divide(
            (correct * mask).sum(axis=1), cnt, out=np.zeros_like(cnt), where=valid
        )
        c = np.divide(
            (conf * mask).sum(axis=1), cnt, out=np.zeros_like(cnt), where=valid
        )
        ece += (cnt / n) * np.abs(acc - c)
    return ece


# ---------------------------------------------------------------- 第1节：配对统计


def load_predictions_csv(path: Path) -> dict[str, Any]:
    """读取预测 CSV 并做一致性校验（prediction/correct/confidence 与概率一致）。"""
    df = pd.read_csv(path)
    required = {"id", "label", "prob_positive", "prediction", "correct"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {sorted(missing)}")
    prob = df["prob_positive"].to_numpy(dtype=np.float64)
    label = df["label"].to_numpy(dtype=np.int64)
    pred = predict_labels(prob)  # 统一阈值 0.5（与 metrics.json 一致）
    pred_col = df["prediction"].to_numpy(dtype=np.int64)
    if not np.array_equal(pred, pred_col):
        raise ValueError(f"{path}: prob_positive>=0.5 重算结果与 prediction 列不一致")
    correct_col = df["correct"].to_numpy(dtype=bool)
    if not np.array_equal(pred == label, correct_col):
        raise ValueError(f"{path}: correct 列与 pred==label 不一致")
    if "confidence" in df.columns:
        conf = np.maximum(prob, 1.0 - prob)
        if not np.allclose(
            conf, df["confidence"].to_numpy(dtype=np.float64), atol=1e-9
        ):
            raise ValueError(f"{path}: confidence 列与 max(p, 1-p) 不一致")
    return {
        "path": str(path),
        "ids": df["id"].astype(str).tolist(),
        "label": label,
        "prob_positive": prob,
        "pred": pred,
    }


def verify_alignment(tables: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """核验三份预测 id 集合与 label 逐条一致；顺序不同时按 fusion 顺序重排。"""
    if "fusion" not in tables:
        raise ValueError("tables 必须包含 fusion 作为顺序基准")
    ref_ids = tables["fusion"]["ids"]
    reordered: list[str] = []
    for name, table in tables.items():
        if set(table["ids"]) != set(ref_ids):
            raise ValueError(f"{name} 与 fusion 的 id 集合不一致")
        if table["ids"] != ref_ids:
            order = {iid: i for i, iid in enumerate(table["ids"])}
            idx = np.asarray([order[iid] for iid in ref_ids], dtype=np.int64)
            table["label"] = table["label"][idx]
            table["prob_positive"] = table["prob_positive"][idx]
            table["pred"] = table["pred"][idx]
            table["ids"] = list(ref_ids)
            reordered.append(name)
    labels = tables["fusion"]["label"]
    for name, table in tables.items():
        if not np.array_equal(table["label"], labels):
            raise ValueError(f"{name} 与 fusion 的 label 逐条不一致")
    return {
        "ids_match": True,
        "labels_match": True,
        "n_samples": len(ref_ids),
        "reordered_to_fusion_order": reordered,
        "order_reference": "fusion",
    }


def paired_macro_f1_bootstrap(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """同一批重采样索引的配对 bootstrap：各模型边际 Macro-F1 区间 + 两两差值。"""
    y = np.asarray(y, dtype=np.int64).ravel()
    n = y.size
    rng = np.random.default_rng(seed)
    idx = bootstrap_indices(n, n_boot, rng)
    y_b = y[idx]
    point: dict[str, float] = {}
    samples: dict[str, np.ndarray] = {}
    for name in MODEL_ORDER:
        if name not in preds:
            raise ValueError(f"preds 缺少 {name}")
        pred = np.asarray(preds[name], dtype=np.int64).ravel()
        if pred.shape != y.shape:
            raise ValueError(f"{name} 的 pred 与 y 长度不一致")
        point[name] = float(macro_f1(y, pred))
        samples[name] = macro_f1_batch(y_b, pred[idx])
    models = {
        name: {
            "macro_f1_point": point[name],
            "macro_f1_ci95": [
                float(np.percentile(samples[name], 2.5)),
                float(np.percentile(samples[name], 97.5)),
            ],
        }
        for name in MODEL_ORDER
    }
    deltas = []
    for a, b in COMPARISONS:
        delta_b = samples[a] - samples[b]
        lo, hi = (float(v) for v in np.percentile(delta_b, [2.5, 97.5]))
        deltas.append(
            {
                "comparison": f"{a} - {b}",
                "model_a": a,
                "model_b": b,
                "delta_point": point[a] - point[b],
                "delta_mean": float(delta_b.mean()),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "includes_zero": bool(lo <= 0.0 <= hi),
                "p_delta_gt0": float(np.mean(delta_b > 0)),
                "p_delta_lt0": float(np.mean(delta_b < 0)),
            }
        )
    return {
        "n_samples": n,
        "n_boot": n_boot,
        "seed": seed,
        "models": models,
        "deltas": deltas,
        "note": (
            "Macro-F1 不是比例，无 Wilson 区间；边际区间与两两差值使用同一批重采样索引"
            "（同一次重采样内同时评估三个模型，即配对设计）。"
            "includes_zero=True 表示该差值的 95% CI 包含 0，在 0.05 水平不显著。"
        ),
    }


def model_summary_with_wilson(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Accuracy/两类召回的 Wilson 95% CI 与点估计（Macro-F1 点估计）。"""
    y, pred = _check_binary_pair(y, pred)
    n = y.size
    acc_k = int(np.sum(pred == y))
    acc_lo, acc_hi = wilson_interval(acc_k, n)
    summary: dict[str, Any] = {
        "n": n,
        "accuracy": acc_k / n,
        "accuracy_ci95_wilson": [acc_lo, acc_hi],
        "macro_f1": float(macro_f1(y, pred)),
    }
    for cls, key in ((0, "negative"), (1, "positive")):
        support = int(np.sum(y == cls))
        hit = int(np.sum((pred == cls) & (y == cls)))
        lo, hi = wilson_interval(hit, support)
        summary[f"{key}_recall"] = hit / support
        summary[f"{key}_recall_ci95_wilson"] = [lo, hi]
        summary[f"{key}_support"] = support
    return summary


# ---------------------------------------------------------------- 第2节：ECE 审计


def reliability_bins(y, p, n_bins: int = N_BINS) -> list[dict[str, Any]]:
    """15 等宽置信度分箱可靠性数据（与 metrics.expected_calibration_error 同口径）。"""
    y, p = _as_prob_label(y, p)
    pred = predict_labels(p)
    conf = np.maximum(p, 1.0 - p)
    correct = (pred == y).astype(np.float64)
    bin_idx = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        row: dict[str, Any] = {
            "bin": b,
            "bin_lo": b / n_bins,
            "bin_hi": (b + 1) / n_bins,
            "count": count,
            "mean_confidence": None,
            "mean_accuracy": None,
            "gap": None,
        }
        if count > 0:
            mean_conf = float(conf[mask].mean())
            mean_acc = float(correct[mask].mean())
            row["mean_confidence"] = mean_conf
            row["mean_accuracy"] = mean_acc
            row["gap"] = mean_acc - mean_conf
        rows.append(row)
    return rows


def compute_oof_direction(
    p_fixed_val: np.ndarray,
    y_val: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED_DEFAULT,
) -> np.ndarray:
    """validation 原始融合概率的 direction 校准折外（OOF）概率。

    局部导入 calibration：避免脚本启动即加载 torch。零翻转由该函数保证。
    """
    from calibration import direction_oof_probs

    return direction_oof_probs(p_fixed_val, y_val, n_splits=n_splits, seed=seed)


def ece_audit(
    y_val: np.ndarray,
    p_fixed_val: np.ndarray,
    oof: np.ndarray,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    n_splits: int = 5,
    oof_seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """validation raw/OOF ECE + final in-sample/test ECE 对照与解释。"""
    raw_ece = float(expected_calibration_error(y_val, p_fixed_val, n_bins=N_BINS))
    oof_ece = float(expected_calibration_error(y_val, oof, n_bins=N_BINS))
    zero_flip = bool(
        np.array_equal((oof >= 0.5).astype(np.int64), predict_labels(p_fixed_val))
    )
    val_ece_final = float(val_metrics["ece"])
    test_ece_final = float(test_metrics["ece"])
    explanation = (
        f"final 融合模型的 direction isotonic 校准器以 validation 自身为拟合数据"
        f"（calibration_scope=all），在同一数据上读出的 validation ECE={val_ece_final:.3e}"
        f" 是 in-sample 拟合值：保序回归可以在拟合集上把分箱 |acc-conf| 压到接近 0，"
        f"因此该数值不能作为泛化证据。同一校准器思想的折外版本（{n_splits} 折分层 OOF，"
        f"seed={oof_seed}）给出 raw={raw_ece:.4f} → OOF={oof_ece:.4f}，"
        f"final test ECE={test_ece_final:.4f}，二者才是对未见数据校准水平的诚实估计。"
    )
    return {
        "n_validation": int(y_val.size),
        "oof_n_splits": n_splits,
        "oof_seed": oof_seed,
        "validation_raw_fusion_ece": raw_ece,
        "validation_oof_direction_ece": oof_ece,
        "oof_zero_flip": zero_flip,
        "final_validation_insample_ece": val_ece_final,
        "final_test_ece": test_ece_final,
        "explanation": explanation,
    }


# ---------------------------------------------------------------- 第3节：风险—覆盖


def risk_coverage_points(
    y: np.ndarray,
    p: np.ndarray,
    coverages: tuple[float, ...] = COVERAGES,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> list[dict[str, Any]]:
    """按 confidence 降序的 selective prediction 表 + bootstrap 区间。

    随机拒答常数基线：随机保留 k 条时期望 Accuracy/Error 与全量相同（精确相等），
    期望 ECE 用同规模随机子集的 Monte Carlo 均值估计。
    """
    y, p = _as_prob_label(y, p)
    n = y.size
    conf = np.maximum(p, 1.0 - p)
    order = np.argsort(-conf, kind="stable")
    pred = predict_labels(p)
    pred_all = pred[order]
    y_all = y[order]
    p_all = p[order]
    acc_full = float(np.mean(pred_all == y_all))
    err_full = 1.0 - acc_full
    ece_full = float(expected_calibration_error(y_all, p_all, n_bins=N_BINS))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for c in coverages:
        k = round(c * n)
        y_s, pred_s = y_all[:k], pred_all[:k]
        acc = float(np.mean(pred_s == y_s))
        fp = int(np.sum((y_s == 0) & (pred_s == 1)))
        fn = int(np.sum((y_s == 1) & (pred_s == 0)))
        recall: dict[str, float | None] = {}
        for cls, key in ((0, "negative_recall"), (1, "positive_recall")):
            support = int(np.sum(y_s == cls))
            recall[key] = (
                float(np.sum((pred_s == cls) & (y_s == cls)) / support)
                if support
                else None
            )
        idx = rng.integers(0, k, size=(n_boot, k))
        y_b, pred_b = y_s[idx], pred_s[idx]
        acc_ci = np.percentile(accuracy_batch(y_b, pred_b), [2.5, 97.5])
        mf1_ci = np.percentile(macro_f1_batch(y_b, pred_b), [2.5, 97.5])
        rec_ci: dict[str, list[float] | None] = {}
        for cls, key in ((0, "negative_recall"), (1, "positive_recall")):
            r = recall_batch(y_b, pred_b, cls)
            valid = r[~np.isnan(r)]
            rec_ci[key] = (
                [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
                if valid.size
                else None
            )
        rand_idx = rng.integers(0, n, size=(n_boot, k))
        ece_rand = float(np.mean(ece_batch(y_all[rand_idx], p_all[rand_idx])))
        rows.append(
            {
                "coverage": c,
                "k": k,
                "accuracy": acc,
                "accuracy_ci95": [float(acc_ci[0]), float(acc_ci[1])],
                "macro_f1": float(macro_f1(y_s, pred_s)),
                "macro_f1_ci95": [float(mf1_ci[0]), float(mf1_ci[1])],
                "negative_recall": recall["negative_recall"],
                "negative_recall_ci95": rec_ci["negative_recall"],
                "positive_recall": recall["positive_recall"],
                "positive_recall_ci95": rec_ci["positive_recall"],
                "error_rate": (fp + fn) / k,
                "error_rate_ci95": [1.0 - float(acc_ci[1]), 1.0 - float(acc_ci[0])],
                "fp": fp,
                "fn": fn,
                "random_baseline_accuracy": acc_full,
                "random_baseline_error_rate": err_full,
                "random_baseline_ece_mc": ece_rand,
                "full_ece": ece_full,
            }
        )
    return rows


# ---------------------------------------------------------------- 第4节：先验情景


def prior_reweight_metrics(cm: np.ndarray, target_pos_prior: float) -> dict[str, Any]:
    """把 2x2 混淆矩阵按目标正类先验重加权后的指标。

    权重 w_cls = target_prior / empirical_prior（按真实类别作用于混淆矩阵行列）。
    召回率 = TP/(TP+FN) 只依赖真实类内比例，同一类内权重相消，故不随先验改变；
    Accuracy 与 Macro-F1（经 precision）会改变。这是情景分析，非重新预测。
    """
    cm = np.asarray(cm, dtype=np.float64)
    if cm.shape != (2, 2):
        raise ValueError(f"cm 应为 2x2，得到 {cm.shape}")
    if not 0.0 < target_pos_prior < 1.0:
        raise ValueError(f"target_pos_prior 必须在 (0,1)，得到 {target_pos_prior}")
    n_pos = float(cm[1].sum())
    n_neg = float(cm[0].sum())
    total = n_pos + n_neg
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError("经验先验为 0，无法重加权")
    w_pos = target_pos_prior * total / n_pos
    w_neg = (1.0 - target_pos_prior) * total / n_neg
    w = np.asarray([w_neg, w_pos])
    wcm = cm * w[:, None]
    weighted_acc = float(np.trace(wcm) / wcm.sum())
    f1s: dict[int, float] = {}
    for cls in (0, 1):
        tp = float(wcm[cls, cls])
        prec_denom = float(wcm[:, cls].sum())
        rec_denom = float(wcm[cls, :].sum())
        prec = tp / prec_denom if prec_denom > 0 else 0.0
        rec = tp / rec_denom if rec_denom > 0 else 0.0
        f1s[cls] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {
        "target_pos_prior": float(target_pos_prior),
        "weighted_accuracy": weighted_acc,
        "weighted_macro_f1": 0.5 * (f1s[0] + f1s[1]),
        "weighted_negative_recall": float(wcm[0, 0] / wcm[0, :].sum()),
        "weighted_positive_recall": float(wcm[1, 1] / wcm[1, :].sum()),
        "weight_negative": float(w_neg),
        "weight_positive": float(w_pos),
    }


# ---------------------------------------------------------------- 第5节：120 条 MDE


def mde_120(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    n_draw: int = MDE_N_DRAW,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """从 test 有放回抽 n_draw 条 × n_boot 次：绝对 Macro-F1 区间与配对 Δ 区间。"""
    y = np.asarray(y, dtype=np.int64).ravel()
    n = y.size
    if not 0 < n_draw <= n:
        raise ValueError(f"n_draw 必须在 (0, {n}]，得到 {n_draw}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n_draw))
    y_b = y[idx]
    samples: dict[str, np.ndarray] = {}
    point: dict[str, float] = {}
    for name in MODEL_ORDER:
        pred = np.asarray(preds[name], dtype=np.int64).ravel()
        point[name] = float(macro_f1(y, pred))
        samples[name] = macro_f1_batch(y_b, pred[idx])
    models = {
        name: {
            "macro_f1_point": point[name],
            "macro_f1_ci95": [
                float(np.percentile(samples[name], 2.5)),
                float(np.percentile(samples[name], 97.5)),
            ],
        }
        for name in MODEL_ORDER
    }
    deltas = []
    for a, b in (("fusion", "laya_j"), ("fusion", "baseline")):
        d = samples[a] - samples[b]
        lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
        deltas.append(
            {
                "comparison": f"{a} - {b}",
                "delta_point_full_test": point[a] - point[b],
                "delta_mean_120": float(d.mean()),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "includes_zero": bool(lo <= 0.0 <= hi),
                "p_delta_gt0": float(np.mean(d > 0)),
                "p_delta_lt0": float(np.mean(d < 0)),
                "p_delta_eq0": float(np.mean(d == 0)),
            }
        )
    return {
        "n_test": n,
        "n_draw": n_draw,
        "n_boot": n_boot,
        "seed": seed,
        "sampling": "有放回（bootstrap）抽样模拟 120 条评测集，三模型共用同一批索引（配对）",
        "models": models,
        "deltas": deltas,
        "note": (
            "区间为 2000 次重采样 Macro-F1（或差值）的 2.5/97.5 百分位；"
            "符号比例为 Δ>0 / Δ<0 / Δ=0 的重采样占比。120 条下区间宽，"
            "仅用于说明样本量对区分模型能力的限制，不构成模型优劣结论。"
        ),
    }


# ---------------------------------------------------------------- 输出


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"无法序列化: {type(obj)!r}")


def significance_note(deltas: list[dict[str, Any]]) -> str:
    significant = [d["comparison"] for d in deltas if not d["includes_zero"]]
    if significant:
        return (
            f"Macro-F1 配对 bootstrap 95% CI 不含 0 的比较：{'、'.join(significant)}；"
            "其余两两比较均包含 0，在 0.05 水平无显著差异，报告中不得写显著优势。"
        )
    return (
        "所有两两 Macro-F1 差值的配对 bootstrap 95% CI 均包含 0："
        "三模型在 test 上无显著差异，报告不得写任何显著优势。"
    )


def write_outputs(
    payload: dict[str, Any], tables: dict[str, pd.DataFrame], out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    json_path = out_dir / "report_stats.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    written.append(json_path)
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        written.append(path)
    return written


# ---------------------------------------------------------------- 图表
#
# 三张图共用 src/visualization.py 的报告样式（白底、低饱和调色、统一字号）。
# 样式契约（集中定义于 src/visualization.py，本文件经其导入生效）：
# - REPORT_RCPARAMS：sans-serif 字体栈、svg.fonttype="none"、pdf.fonttype=42；
# - save_report_figure：.png（dpi=600 位图）+ .pdf（矢量）双格式导出；
# - run_panel_alignment_gate：内部调用 require_matplotlib_panel_alignment(
#   fig, tolerance_pt=1.5, ...)，多面板图导出前强制 1.5 pt 对齐审计，
#   审计 JSON/overlay 写入 artifacts/report_assets/qa/。


def _qa_dir(out_dir: Path) -> Path:
    """stats 图的 QA 目录：report_assets 子目录 → 上级 report_assets/qa。"""
    if out_dir.parent.name == "report_assets":
        return out_dir.parent / "qa"
    return out_dir / "qa"


def _make_reliability_figure(
    payload: dict[str, Any], bins_frames: dict[str, list[dict]], qa: Path
) -> Figure:
    """图1：可靠性（a: final test 融合；b: validation raw vs 折外校准）。

    证据角色：a 证明 test 概率校准水平（ECE=0.0162，缺口条=|acc-conf|）；
    b 证明 in-sample ECE≈0 不能作为泛化证据，折外口径才是诚实估计。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from visualization import (
        REPORT_COLORS,
        place_panel_labels,
        run_panel_alignment_gate,
        style_axes,
    )

    blue, orange, green = (
        REPORT_COLORS["blue"],
        REPORT_COLORS["orange"],
        REPORT_COLORS["green"],
    )
    gray, gap_color = REPORT_COLORS["gray"], REPORT_COLORS["gap"]
    audit = payload["ece_audit"]

    fig = Figure(figsize=(9.6, 4.35), layout="constrained")
    FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(1, 2)

    def _reliability_panel(ax, bins, title: str, *, draw_curve: bool = True):
        xs = [b["mean_confidence"] for b in bins if b["count"] > 0]
        ys = [b["mean_accuracy"] for b in bins if b["count"] > 0]
        gaps = [b["gap"] for b in bins if b["count"] > 0]
        if draw_curve:
            # 缺口条 + 分箱均值曲线：final test 面板的 hero 证据
            for x, y, g in zip(xs, ys, gaps):
                ax.bar(
                    x, abs(g), bottom=min(x, y), width=0.016, color=gap_color, alpha=0.9
                )
            ax.plot(xs, ys, "o-", lw=1.5, ms=4.5, color=blue, label="分箱均值")
        # 对角线只画到可见范围：数据坐标 (0,0)→(1,1) 的未裁剪几何会越出
        # 坐标区（xlim 从 0.45 起），在 PDF 里与面板下方图例的包围盒相交，
        # 触发 collision audit 的 text-stroke 误报。
        ax.plot(
            [0.45, 1.02], [0.45, 1.02], ls="--", lw=1, color=gray, label="完美校准 y=x"
        )
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(0.45, 1.02)
        ax.set_xticks((0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
        ax.set_yticks((0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
        ax.set_xlabel("平均置信度")
        ax.set_ylabel("分箱准确率")
        ax.set_title(title)
        style_axes(ax)

    _reliability_panel(
        ax1,
        bins_frames["test_fusion"],
        "final test：融合概率可靠性（15 等宽箱，n = 776）",
    )

    _reliability_panel(
        ax2,
        bins_frames["validation_oof"],
        "validation：原始 vs 折外 direction 校准",
        draw_curve=False,
    )
    ax2.plot(
        [b["mean_confidence"] for b in bins_frames["validation_raw"] if b["count"] > 0],
        [b["mean_accuracy"] for b in bins_frames["validation_raw"] if b["count"] > 0],
        "o-",
        lw=1.5,
        ms=4.5,
        color=orange,
    )
    ax2.plot(
        [b["mean_confidence"] for b in bins_frames["validation_oof"] if b["count"] > 0],
        [b["mean_accuracy"] for b in bins_frames["validation_oof"] if b["count"] > 0],
        "o-",
        lw=1.5,
        ms=4.5,
        color=green,
    )
    # 共享图例放在两面板下方（outside lower center）：轴内无边框文字会被
    # 浅色网格线几何穿过（collision audit text-stroke FAIL），故所有文字
    # 一律移出坐标轴；ECE 数值并入图例条目，in-sample 警示作为图例标题。
    fusion_ece = float(payload["paired_stats"]["test_prob_metrics"]["fusion"]["ece"])
    handles = [
        Line2D([], [], ls="--", lw=1, color=gray, label="完美校准 y=x"),
        Line2D(
            [],
            [],
            marker="o",
            ls="-",
            lw=1.5,
            ms=4.5,
            color=blue,
            label=f"分箱均值（final test，ECE {fusion_ece:.4f}）",
        ),
        Patch(facecolor=gap_color, label="可靠性缺口 |acc − conf|"),
        Line2D(
            [],
            [],
            marker="o",
            ls="-",
            lw=1.5,
            ms=4.5,
            color=orange,
            label=f"原始融合 p_fixed（ECE {audit['validation_raw_fusion_ece']:.4f}）",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="-",
            lw=1.5,
            ms=4.5,
            color=green,
            label=f"折外 direction 校准（ECE {audit['validation_oof_direction_ece']:.4f}）",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3,
        title=(
            f"in-sample final ECE ≈ {audit['final_validation_insample_ece']:.1e}"
            " 为拟合值，不能作为泛化证据；以折外 OOF 与 test ECE 为准"
        ),
        title_fontproperties={"size": 9.5, "weight": "bold"},
    )
    place_panel_labels(fig, {ax1: "a", ax2: "b"})

    run_panel_alignment_gate(
        fig,
        json_out=qa / "fig_reliability.alignment.json",
        overlay_svg=qa / "fig_reliability.alignment.svg",
    )
    return fig


def _make_risk_coverage_figure(payload: dict[str, Any], qa: Path) -> Figure:
    """图2：风险—覆盖（单面板，final test，n=776）。

    证据角色：按 confidence 降序降低覆盖时 Accuracy 单调优于随机拒答常数基线。
    错误率恒等于 1 − Accuracy（同一定义），不再用第二个 y 轴重复编码；
    关键错误率数值以图例注释保留。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from visualization import (
        REPORT_COLORS,
        run_panel_alignment_gate,
        style_axes,
    )

    blue, gray = REPORT_COLORS["blue"], REPORT_COLORS["gray"]
    fig = Figure(figsize=(7.4, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    rows = sorted(payload["risk_coverage"], key=lambda r: r["coverage"])
    cov = [r["coverage"] for r in rows]
    acc = [r["accuracy"] for r in rows]
    acc_lo = [r["accuracy_ci95"][0] for r in rows]
    acc_hi = [r["accuracy_ci95"][1] for r in rows]
    base_acc = rows[0]["random_baseline_accuracy"]
    # rows 按 coverage 升序：rows[0] = 覆盖 0.60（最左点），rows[-1] = 全量
    err_cov60 = rows[0]["error_rate"]
    err_full = rows[-1]["error_rate"]

    ax.fill_between(cov, acc_lo, acc_hi, color=blue, alpha=0.15)
    ax.plot(cov, acc, "o-", color=blue, lw=1.8, ms=4.5)
    ax.axhline(base_acc, ls="--", lw=1.2, color=gray)
    # 图例移到面板下方（outside lower center）：轴内无边框文字会被网格线与
    # 基线几何穿过（collision audit text-stroke FAIL）；错误率恒等于
    # 1 − Accuracy，不再用第二 y 轴重复编码，关键数值并入图例。
    ax.set_xlim(0.58, 1.03)
    ax.set_ylim(0.885, 1.005)
    ax.set_xticks((0.6, 0.7, 0.8, 0.9, 1.0))
    ax.set_yticks((0.90, 0.92, 0.94, 0.96, 0.98, 1.00))
    ax.set_xlabel("coverage（保留样本比例）")
    ax.set_ylabel("Accuracy")
    ax.set_title("风险—覆盖曲线（final test，n = 776）")
    style_axes(ax)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="-",
                lw=1.8,
                ms=4.5,
                color=blue,
                label="Accuracy（置信度降序覆盖）",
            ),
            Line2D(
                [],
                [],
                ls="--",
                lw=1.2,
                color=gray,
                label=f"随机拒答基线 = {base_acc:.4f}",
            ),
            Line2D(
                [],
                [],
                color="none",
                label=(
                    f"覆盖 0.60：Accuracy {acc[0]:.3f}（错误率 {err_cov60:.3f}）"
                    f"→ 全量：Accuracy {acc[-1]:.3f}（错误率 {err_full:.3f}）"
                ),
            ),
        ],
        loc="outside lower center",
        ncol=1,
    )

    run_panel_alignment_gate(
        fig,
        json_out=qa / "fig_risk_coverage.alignment.json",
        overlay_svg=qa / "fig_risk_coverage.alignment.svg",
    )
    return fig


def _make_prior_sensitivity_figure(payload: dict[str, Any], qa: Path) -> Figure:
    """图3：先验敏感性（a: 加权 Accuracy；b: 加权 Macro-F1，情景分析）。

    证据角色：模型排序在 50/50–70/30 先验情景下保持稳定；召回率不随先验改变。
    经验先验位置（原始未重加权指标）用竖虚线标出并在共享图例中说明。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from visualization import (
        MODEL_COLORS,
        MODEL_LABELS,
        REPORT_COLORS,
        place_panel_labels,
        run_panel_alignment_gate,
        style_axes,
    )

    gray = REPORT_COLORS["gray"]
    fig = Figure(figsize=(9.6, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax_a, ax_f = fig.subplots(1, 2)
    scenarios = payload["prior_scenarios"]
    empirical_prior = float(scenarios["empirical_pos_prior"])

    for name in ("fusion", "laya_j", "baseline"):
        by_prior = {s["target_pos_prior"]: s for s in scenarios["models"][name]}
        pts = sorted(set(by_prior) | {empirical_prior})
        acc_series, f1_series = [], []
        for x in pts:
            if math.isclose(x, empirical_prior):
                acc_series.append(scenarios["original"][name]["accuracy"])
                f1_series.append(scenarios["original"][name]["macro_f1"])
            else:
                acc_series.append(by_prior[x]["weighted_accuracy"])
                f1_series.append(by_prior[x]["weighted_macro_f1"])
        color = MODEL_COLORS[name]
        ax_a.plot(
            pts, acc_series, "o-", color=color, lw=1.6, ms=4.5, label=MODEL_LABELS[name]
        )
        ax_f.plot(
            pts, f1_series, "o-", color=color, lw=1.6, ms=4.5, label=MODEL_LABELS[name]
        )

    for ax in (ax_a, ax_f):
        ax.axvline(empirical_prior, ls=":", lw=1.1, color=gray)
        ax.set_xlim(0.48, 0.72)
        ax.set_xticks((0.5, 0.6, 0.7))
        ax.set_xlabel("目标正类先验（正:负）")
        style_axes(ax)
    ax_a.set_ylim(0.86, 0.925)
    ax_a.set_yticks((0.86, 0.88, 0.90, 0.92))
    ax_a.set_ylabel("加权 Accuracy")
    ax_a.set_title("重加权 Accuracy")
    ax_f.set_ylim(0.86, 0.902)
    ax_f.set_yticks((0.86, 0.87, 0.88, 0.89, 0.90))
    ax_f.set_ylabel("加权 Macro-F1")
    ax_f.set_title("重加权 Macro-F1")

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="-",
            lw=1.6,
            ms=4.5,
            color=MODEL_COLORS[name],
            label=MODEL_LABELS[name],
        )
        for name in ("fusion", "laya_j", "baseline")
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls=":",
            lw=1.1,
            color=gray,
            label=f"test 经验先验 {empirical_prior:.3f}",
        )
    )
    # 情景说明并入共享图例标题：constrained layout 下 suptitle 与
    # outside upper 图例会重叠，图例标题是确定不重叠的承载方式。
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=4,
        title=(
            "类别先验敏感性：test 混淆矩阵重加权情景"
            "（非重新预测；两类召回率不随先验改变）"
        ),
        title_fontproperties={"size": 11.5, "weight": "bold"},
    )
    place_panel_labels(fig, {ax_a: "a", ax_f: "b"})

    run_panel_alignment_gate(
        fig,
        json_out=qa / "fig_prior_sensitivity.alignment.json",
        overlay_svg=qa / "fig_prior_sensitivity.alignment.svg",
    )
    return fig


def make_figures(
    payload: dict[str, Any], bins_frames: dict[str, list[dict]], out_dir: Path
) -> list[Path]:
    from visualization import apply_report_style, save_report_figure

    apply_report_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    qa = _qa_dir(out_dir)
    qa.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written += save_report_figure(
        _make_reliability_figure(payload, bins_frames, qa),
        out_dir / "fig_reliability",
    )
    written += save_report_figure(
        _make_risk_coverage_figure(payload, qa),
        out_dir / "fig_risk_coverage",
    )
    written += save_report_figure(
        _make_prior_sensitivity_figure(payload, qa),
        out_dir / "fig_prior_sensitivity",
    )
    return written


# ---------------------------------------------------------------- 主流程


def build_payload(
    baseline_path: Path,
    laya_j_path: Path,
    fusion_path: Path,
    gate_path: Path,
    val_metrics_path: Path,
    test_metrics_path: Path,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, list[dict]]]:
    tables = {
        "baseline": load_predictions_csv(baseline_path),
        "laya_j": load_predictions_csv(laya_j_path),
        "fusion": load_predictions_csv(fusion_path),
    }
    alignment = verify_alignment(tables)
    y = tables["fusion"]["label"]
    preds = {name: tables[name]["pred"] for name in MODEL_ORDER}
    probs = {name: tables[name]["prob_positive"] for name in MODEL_ORDER}

    # 1) 配对统计
    model_summaries = {
        name: model_summary_with_wilson(y, preds[name]) for name in MODEL_ORDER
    }
    paired = paired_macro_f1_bootstrap(y, preds, n_boot=n_boot, seed=seed)

    # 2) ECE 审计
    gate = pd.read_csv(gate_path)
    gate_required = {"label", "p_fixed"}
    gate_missing = gate_required - set(gate.columns)
    if gate_missing:
        raise ValueError(f"{gate_path} 缺少列: {sorted(gate_missing)}")
    y_val = gate["label"].to_numpy(dtype=np.int64)
    p_fixed = gate["p_fixed"].to_numpy(dtype=np.float64)
    val_metrics = json.loads(val_metrics_path.read_text(encoding="utf-8"))
    test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    oof = compute_oof_direction(p_fixed, y_val)
    audit = ece_audit(y_val, p_fixed, oof, val_metrics, test_metrics)
    test_prob_metrics = {
        name: {
            "brier": brier_score(y, probs[name]),
            "nll": negative_log_likelihood(y, probs[name]),
            "ece": float(expected_calibration_error(y, probs[name], n_bins=N_BINS)),
        }
        for name in MODEL_ORDER
    }
    audit["test_prob_metrics"] = test_prob_metrics

    # 3) 风险—覆盖（final 融合 test 概率）
    risk_cov = risk_coverage_points(y, probs["fusion"], n_boot=n_boot, seed=seed)

    # 4) 先验情景
    original = {
        name: {
            "accuracy": model_summaries[name]["accuracy"],
            "macro_f1": model_summaries[name]["macro_f1"],
        }
        for name in MODEL_ORDER
    }
    cms = {name: confusion_matrix(y, preds[name]) for name in MODEL_ORDER}
    empirical_pos_prior = float(np.mean(y == 1))
    prior_models = {
        name: [prior_reweight_metrics(cms[name], s) for s in PRIOR_SCENARIOS]
        for name in MODEL_ORDER
    }
    prior_scenarios = {
        "analysis_type": "情景分析：将 test 混淆矩阵按目标先验重加权，非重新预测；召回率不随先验改变",
        "empirical_pos_prior": empirical_pos_prior,
        "test_supports": {
            "positive": int(np.sum(y == 1)),
            "negative": int(np.sum(y == 0)),
        },
        "original": original,
        "models": prior_models,
    }

    # 5) 120 条 MDE
    mde = mde_120(y, preds, n_boot=n_boot, seed=seed)

    payload = {
        "meta": {
            "inputs": {
                "baseline": str(baseline_path),
                "laya_j": str(laya_j_path),
                "fusion": str(fusion_path),
                "gate_validation_probs": str(gate_path),
                "validation_metrics": str(val_metrics_path),
                "test_metrics": str(test_metrics_path),
            },
            "n_boot": n_boot,
            "seed": seed,
            "n_bins": N_BINS,
            "wilson_z": WILSON_Z,
            "coverages": list(COVERAGES),
            "prior_scenarios_pos_prior": list(PRIOR_SCENARIOS),
            "mde_n_draw": MDE_N_DRAW,
            "policy": "只读最终预测，不训练、不修改模型；test 输入不参与任何调整",
        },
        "alignment": alignment,
        "paired_stats": {
            "models": model_summaries,
            "macro_f1_bootstrap": paired,
            "test_prob_metrics": test_prob_metrics,
        },
        "ece_audit": audit,
        "risk_coverage": risk_cov,
        "prior_scenarios": prior_scenarios,
        "mde_120": mde,
        "significance_note": significance_note(paired["deltas"]),
    }

    # CSV 表
    paired_rows = []
    for name in MODEL_ORDER:
        s = model_summaries[name]
        paired_rows.append(
            {
                "model": name,
                "n": s["n"],
                "accuracy": s["accuracy"],
                "accuracy_ci95_lo": s["accuracy_ci95_wilson"][0],
                "accuracy_ci95_hi": s["accuracy_ci95_wilson"][1],
                "macro_f1": s["macro_f1"],
                "macro_f1_ci95_lo": paired["models"][name]["macro_f1_ci95"][0],
                "macro_f1_ci95_hi": paired["models"][name]["macro_f1_ci95"][1],
                "negative_recall": s["negative_recall"],
                "negative_recall_ci95_lo": s["negative_recall_ci95_wilson"][0],
                "negative_recall_ci95_hi": s["negative_recall_ci95_wilson"][1],
                "negative_support": s["negative_support"],
                "positive_recall": s["positive_recall"],
                "positive_recall_ci95_lo": s["positive_recall_ci95_wilson"][0],
                "positive_recall_ci95_hi": s["positive_recall_ci95_wilson"][1],
                "positive_support": s["positive_support"],
            }
        )
    bins_frames = {
        "test_fusion": reliability_bins(y, probs["fusion"]),
        "test_baseline": reliability_bins(y, probs["baseline"]),
        "test_laya_j": reliability_bins(y, probs["laya_j"]),
        "validation_raw": reliability_bins(y_val, p_fixed),
        "validation_oof": reliability_bins(y_val, oof),
    }
    tables_out = {
        "paired_metrics": pd.DataFrame(paired_rows),
        "macro_f1_bootstrap_deltas": pd.DataFrame(paired["deltas"]),
        "ece_audit": pd.DataFrame(
            [
                {
                    "scope": "validation_raw_fusion_p_fixed",
                    "n": audit["n_validation"],
                    "ece": audit["validation_raw_fusion_ece"],
                },
                {
                    "scope": "validation_oof_direction",
                    "n": audit["n_validation"],
                    "ece": audit["validation_oof_direction_ece"],
                },
                {
                    "scope": "final_validation_insample",
                    "n": val_metrics["n_samples"],
                    "ece": audit["final_validation_insample_ece"],
                },
                {
                    "scope": "final_test",
                    "n": test_metrics["n_samples"],
                    "ece": audit["final_test_ece"],
                },
            ]
        ),
        "test_prob_metrics": pd.DataFrame(
            [
                {"model": name, "brier": m["brier"], "nll": m["nll"], "ece": m["ece"]}
                for name, m in test_prob_metrics.items()
            ]
        ),
        "reliability_bins": pd.DataFrame(
            [
                {"scope": scope, **row}
                for scope, rows in bins_frames.items()
                for row in rows
            ]
        ),
        "risk_coverage": pd.DataFrame(
            [
                {
                    "coverage": r["coverage"],
                    "k": r["k"],
                    "accuracy": r["accuracy"],
                    "accuracy_ci95_lo": r["accuracy_ci95"][0],
                    "accuracy_ci95_hi": r["accuracy_ci95"][1],
                    "macro_f1": r["macro_f1"],
                    "macro_f1_ci95_lo": r["macro_f1_ci95"][0],
                    "macro_f1_ci95_hi": r["macro_f1_ci95"][1],
                    "negative_recall": r["negative_recall"],
                    "negative_recall_ci95_lo": (
                        r["negative_recall_ci95"][0]
                        if r["negative_recall_ci95"] is not None
                        else None
                    ),
                    "negative_recall_ci95_hi": (
                        r["negative_recall_ci95"][1]
                        if r["negative_recall_ci95"] is not None
                        else None
                    ),
                    "positive_recall": r["positive_recall"],
                    "positive_recall_ci95_lo": (
                        r["positive_recall_ci95"][0]
                        if r["positive_recall_ci95"] is not None
                        else None
                    ),
                    "positive_recall_ci95_hi": (
                        r["positive_recall_ci95"][1]
                        if r["positive_recall_ci95"] is not None
                        else None
                    ),
                    "error_rate": r["error_rate"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                    "random_baseline_accuracy": r["random_baseline_accuracy"],
                    "random_baseline_error_rate": r["random_baseline_error_rate"],
                    "random_baseline_ece_mc": r["random_baseline_ece_mc"],
                }
                for r in risk_cov
            ]
        ),
        "prior_scenarios": pd.DataFrame(
            [
                {
                    "model": name,
                    "target_pos_prior": row["target_pos_prior"],
                    "weighted_accuracy": row["weighted_accuracy"],
                    "weighted_macro_f1": row["weighted_macro_f1"],
                    "weighted_negative_recall": row["weighted_negative_recall"],
                    "weighted_positive_recall": row["weighted_positive_recall"],
                }
                for name in MODEL_ORDER
                for row in prior_models[name]
            ]
        ),
        "mde_120": pd.DataFrame(
            [
                {
                    "kind": "absolute",
                    "model": name,
                    "macro_f1_point": m["macro_f1_point"],
                    "ci95_lo": m["macro_f1_ci95"][0],
                    "ci95_hi": m["macro_f1_ci95"][1],
                    "p_gt0": None,
                    "p_lt0": None,
                    "p_eq0": None,
                    "includes_zero": None,
                }
                for name, m in mde["models"].items()
            ]
            + [
                {
                    "kind": "delta",
                    "model": d["comparison"],
                    "macro_f1_point": d["delta_point_full_test"],
                    "ci95_lo": d["ci95_lo"],
                    "ci95_hi": d["ci95_hi"],
                    "p_gt0": d["p_delta_gt0"],
                    "p_lt0": d["p_delta_lt0"],
                    "p_eq0": d["p_delta_eq0"],
                    "includes_zero": d["includes_zero"],
                }
                for d in mde["deltas"]
            ]
        ),
    }
    return payload, tables_out, bins_frames


def main() -> int:
    parser = argparse.ArgumentParser(
        description="最终报告统计：配对统计/ECE 审计/风险—覆盖/先验情景/120 条 MDE"
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    parser.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    payload, tables, bins_frames = build_payload(
        BASELINE_PRED,
        LAYA_J_PRED,
        FUSION_PRED,
        GATE_VAL_PROBS,
        FUSION_VAL_METRICS,
        FUSION_TEST_METRICS,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    if not args.no_figures:
        make_figures(payload, bins_frames, out_dir)
    written = write_outputs(payload, tables, out_dir)

    paired = payload["paired_stats"]["macro_f1_bootstrap"]
    print("对齐:", payload["alignment"])
    for name in MODEL_ORDER:
        s = payload["paired_stats"]["models"][name]
        print(
            f"{name}: acc={s['accuracy']:.4f} [{s['accuracy_ci95_wilson'][0]:.4f},"
            f" {s['accuracy_ci95_wilson'][1]:.4f}] macro_f1={s['macro_f1']:.4f}"
        )
    for d in paired["deltas"]:
        print(
            f"Δ {d['comparison']}: {d['delta_point']:+.4f} [{d['ci95_lo']:.4f},"
            f" {d['ci95_hi']:.4f}] includes_zero={d['includes_zero']}"
        )
    audit = payload["ece_audit"]
    print(
        f"ECE: raw={audit['validation_raw_fusion_ece']:.4f} oof={audit['validation_oof_direction_ece']:.4f}"
        f" final_val(in-sample)={audit['final_validation_insample_ece']:.3e}"
        f" final_test={audit['final_test_ece']:.4f}"
    )
    print(payload["significance_note"])
    print(f"输出 {len(written)} 个文件到 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
