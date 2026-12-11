"""OOF 决策管线拆解分析：变体对比、阈值平台、混合负评与结构实验启动判定。

只复用 artifacts/runs/crossfit 的 3 折 OOF 预测与 artifacts/data 的
train/validation 文本，不训练模型、不访问内部 test。协议口径见
docs/DECISION_PIPELINE_PROTOCOL.md（阈值搜索 0.45–0.60 步长 0.005、
近最优平台容差 0.001、混合负评 1/3 FP 门槛等）。

变体定义（均基于 OOF 正类概率）:
    current          prob_positive_current（原顺序，仅正向一次前向）
    reversed         prob_positive_current_reversed（反向，仅诊断）
    dual_avg         prob_positive_avg（双顺序平均）
    current_fallback 原顺序 + 低置信回退：max(p,1-p)<0.9 时取 prob_baseline
    dual_fallback    双顺序平均 + 同一回退规则（生产管线）

用法（在 code/ 下）:
    uv run python scripts/analyze_oof_decision_pipeline.py

输出:
    artifacts/decision_pipeline/oof_analysis.json
    artifacts/decision_pipeline/oof_analysis.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OOF_CSV = ROOT / "artifacts" / "runs" / "crossfit" / "oof_predictions.csv"
FOLD_CSVS = {
    k: ROOT
    / "artifacts"
    / "runs"
    / "crossfit"
    / f"fold_{k}"
    / "fold_validation_fused.csv"
    for k in (1, 2, 3)
}
TEXT_CSVS = [
    ROOT / "artifacts" / "data" / "train.csv",
    ROOT / "artifacts" / "data" / "validation.csv",
]
DEFAULT_OUT_DIR = ROOT / "artifacts" / "decision_pipeline"

FALLBACK_CONFIDENCE = 0.9  # 与 fusion.py confidence_fallback 一致（严格小于）
SEARCH_LO, SEARCH_HI, SEARCH_STEP = 0.45, 0.60, 0.005
PLATEAU_TOL = 0.001  # 近最优平台容差（协议）
BOOTSTRAP_ITERS = 2000
BOOTSTRAP_SEED = 1234
MIXED_MIN_LEN = 40
N_BINS = 15
COSINE_THRESHOLD = 0.9

# 混合负评规则词表（协议给定，保持原顺序）
TRANSITION_WORDS = (
    "但是",
    "但",
    "不过",
    "然而",
    "却",
    "只是",
    "就是",
    "可惜",
    "遗憾",
    "虽然",
    "尽管",
    "即使",
    "反而",
    "反倒",
    "唯一",
)
POSITIVE_CUES = (
    "不错",
    "很好",
    "满意",
    "推荐",
    "干净",
    "舒适",
    "方便",
    "热情",
    "周到",
    "宽敞",
    "整洁",
    "值得",
    "挺好",
    "好评",
)
NEGATIVE_CUES = (
    "太差",
    "很差",
    "不满",
    "失望",
    "脏",
    "吵",
    "旧",
    "霉",
    "烂",
    "投诉",
    "糟糕",
    "再也不",
    "不值",
    "差劲",
    "恶劣",
    "难受",
)

PLATEAU_VARIANTS = ("current", "dual_avg", "current_fallback", "dual_fallback")


def r(x, nd: int = 6):
    """float 取整到指定位数，便于 JSON/MD 稳定输出。"""
    return round(float(x), nd)


def load_inputs() -> tuple[pd.DataFrame, dict]:
    """加载 OOF 预测、折映射与文本，做完整性校验，返回合并表与校验信息。"""
    oof = pd.read_csv(OOF_CSV, keep_default_na=False)
    oof["label"] = oof["label"].astype(int)
    fold_map: dict[str, int] = {}
    fold_label: dict[str, int] = {}
    for k, path in FOLD_CSVS.items():
        f = pd.read_csv(path, keep_default_na=False)
        f["label"] = f["label"].astype(int)
        dup = int(f["id"].duplicated().sum())
        if dup:
            raise RuntimeError(f"fold_{k} 内 id 重复 {dup} 条")
        for i, lab in zip(f["id"], f["label"]):
            if i in fold_map:
                raise RuntimeError(f"id {i} 出现在多个 fold")
            fold_map[i] = k
            fold_label[i] = int(lab)

    texts = pd.concat(
        [pd.read_csv(p, keep_default_na=False) for p in TEXT_CSVS], ignore_index=True
    )
    if int(texts["id"].duplicated().sum()):
        raise RuntimeError("train+validation 存在重复 id")

    df = oof.copy()
    df["fold"] = df["id"].map(fold_map)
    if int(df["fold"].isna().sum()):
        raise RuntimeError(f"{int(df['fold'].isna().sum())} 条 OOF id 无 fold 归属")
    df["review"] = df["id"].map(texts.set_index("id")["review"])
    label_mismatch = int((df["label"] != df["id"].map(fold_label)).sum())
    if label_mismatch:
        raise RuntimeError(f"OOF 与 fold 文件 label 不一致 {label_mismatch} 条")
    txt_label_mismatch = int(
        (df["label"] != df["id"].map(texts.set_index("id")["label"]).astype(int)).sum()
    )
    if txt_label_mismatch:
        raise RuntimeError(
            f"OOF 与 train/validation label 不一致 {txt_label_mismatch} 条"
        )
    empty_reviews = int((df["review"].str.len() == 0).sum())

    info = {
        "oof_csv": str(OOF_CSV.relative_to(ROOT)),
        "fold_csvs": {str(k): str(p.relative_to(ROOT)) for k, p in FOLD_CSVS.items()},
        "text_csvs": [str(p.relative_to(ROOT)) for p in TEXT_CSVS],
        "n_rows": len(df),
        "fold_sizes": {str(k): int((df["fold"] == k).sum()) for k in (1, 2, 3)},
        "label_counts": {
            "0": int((df["label"] == 0).sum()),
            "1": int((df["label"] == 1).sum()),
        },
        "empty_reviews": empty_reviews,
        "checks": {
            "oof_ids_all_in_one_fold": True,
            "oof_vs_fold_label_mismatch": label_mismatch,
            "oof_vs_text_label_mismatch": txt_label_mismatch,
        },
    }
    return df, info


def fallback_rule(p_laya: np.ndarray, p_baseline: np.ndarray) -> np.ndarray:
    """生产回退规则：Laya 置信度 max(p,1-p) 严格小于 0.9 时取 baseline。"""
    conf = np.maximum(p_laya, 1.0 - p_laya)
    return np.where(conf < FALLBACK_CONFIDENCE, p_baseline, p_laya)


def build_variants(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict]:
    p_cur = df["prob_positive_current"].to_numpy(np.float64)
    p_rev = df["prob_positive_current_reversed"].to_numpy(np.float64)
    p_avg = df["prob_positive_avg"].to_numpy(np.float64)
    p_base = df["prob_baseline"].to_numpy(np.float64)
    variants = {
        "current": p_cur,
        "reversed": p_rev,
        "dual_avg": p_avg,
        "current_fallback": fallback_rule(p_cur, p_base),
        "dual_fallback": fallback_rule(p_avg, p_base),
    }
    # 校验 dual_fallback 与文件内 prob_positive（生产输出，6位小数舍入）一致性
    file_pp = df["prob_positive"].to_numpy(np.float64)
    diff = np.abs(np.round(variants["dual_fallback"], 6) - file_pp)
    check = {
        "rule": f"max(p,1-p) < {FALLBACK_CONFIDENCE} 时取 prob_baseline，否则取 Laya p",
        "max_abs_diff": r(diff.max()),
        "mean_abs_diff": r(diff.mean()),
        "n_diff_gt_0": int((diff > 0).sum()),
        "note": "文件 prob_positive 由 run_crossfit_calibration.py 对 prob_positive_avg "
        "按同一规则融合后取 6 位小数；此处由 OOF 列重建后对比。",
    }
    return variants, check


def ece_from_pred(y: np.ndarray, p: np.ndarray, pred: np.ndarray) -> float:
    """与 src/metrics.expected_calibration_error 同口径（15 等宽箱，预测类置信度）。

    仅用于“逐行阈值不同”的池化场景；固定阈值处直接复用 metrics 函数。
    """
    conf = np.maximum(p, 1.0 - p)
    correct = (pred == y).astype(float)
    bin_idx = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    ece = 0.0
    for b in range(N_BINS):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / y.size) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def classification_metrics(
    y: np.ndarray, p: np.ndarray, pred: np.ndarray, threshold: float | None
) -> dict:
    from metrics import accuracy, macro_f1, per_class_recall

    recalls = per_class_recall(y, pred)
    return {
        "n": int(y.size),
        "threshold": None if threshold is None else r(threshold),
        "accuracy": r(accuracy(y, pred)),
        "macro_f1": r(macro_f1(y, pred)),
        "negative_recall": r(recalls["negative_recall"]),
        "positive_recall": r(recalls["positive_recall"]),
        "ece": r(ece_from_pred(y, p, pred)),
        "ece_n_bins": N_BINS,
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
    }


def variant_report(df: pd.DataFrame, variants: dict[str, np.ndarray]) -> dict:
    from metrics import compute_metrics

    y = df["label"].to_numpy(np.int64)
    out = {}
    for name, p in variants.items():
        m = compute_metrics(y, p, threshold=0.5, n_bins=N_BINS)
        pred = (p >= 0.5).astype(int)
        m["fp"] = int(((pred == 1) & (y == 0)).sum())
        m["fn"] = int(((pred == 0) & (y == 1)).sum())
        m["diagnostic_only"] = name == "reversed"
        out[name] = m
    return out


def component_delta(y: np.ndarray, p_before: np.ndarray, p_after: np.ndarray) -> dict:
    """组件净收益：Macro-F1 差值 + 修正数 / 新增错误数（协议“管线拆解”口径）。"""
    from metrics import macro_f1, predict_labels

    pred_b = predict_labels(p_before, 0.5)
    pred_a = predict_labels(p_after, 0.5)
    changed = pred_b != pred_a
    corrected = int((changed & (pred_a == y) & (pred_b != y)).sum())
    new_err = int((changed & (pred_a != y) & (pred_b == y)).sum())
    f1_b, f1_a = macro_f1(y, pred_b), macro_f1(y, pred_a)
    return {
        "macro_f1_before": r(f1_b),
        "macro_f1_after": r(f1_a),
        "macro_f1_delta": r(f1_a - f1_b),
        "n_pred_changed": int(changed.sum()),
        "corrected": corrected,
        "new_errors": new_err,
        "net": corrected - new_err,
    }


def grid_thresholds() -> list[float]:
    lo_i, hi_i = round(SEARCH_LO * 1000), round(SEARCH_HI * 1000)
    step_i = round(SEARCH_STEP * 1000)
    return [(lo_i + step_i * i) / 1000 for i in range((hi_i - lo_i) // step_i + 1)]


def pick_plateau_threshold(grid: list[float], f1s: list[float]) -> dict:
    """取距最优 Macro-F1 不超过 PLATEAU_TOL 的近最优平台中点；并列取更接近 0.5 者。"""
    best = max(f1s)
    cand = [i for i, f in enumerate(f1s) if f >= best - PLATEAU_TOL]
    runs: list[list[int]] = []
    cur = [cand[0]]
    for i in cand[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    best_runs = [rr for rr in runs if max(f1s[i] for i in rr) >= best - 1e-12]

    def mid(rr: list[int]) -> float:
        return (grid[rr[0]] + grid[rr[-1]]) / 2

    chosen = (
        min(best_runs, key=lambda rr: abs(mid(rr) - 0.5))
        if len(best_runs) > 1
        else best_runs[0]
    )
    return {
        "threshold": r(mid(chosen)),
        "plateau_lo": grid[chosen[0]],
        "plateau_hi": grid[chosen[-1]],
        "best_train_macro_f1": r(best),
        "n_near_optimal_runs": len(runs),
        "n_best_runs": len(best_runs),
    }


def threshold_plateau_analysis(
    df: pd.DataFrame, variants: dict[str, np.ndarray]
) -> dict:
    """外层按 fold 留出评估：另两折搜索阈值，留出折评估，再拼接三折总体指标。"""
    from metrics import macro_f1, predict_labels

    y_all = df["label"].to_numpy(np.int64)
    fold_all = df["fold"].to_numpy(np.int64)
    order = np.arange(len(df))
    grid = grid_thresholds()
    result: dict = {"search_grid": grid, "tolerance": PLATEAU_TOL, "variants": {}}
    for name in PLATEAU_VARIANTS:
        p = variants[name]
        per_fold = []
        pooled_pred = np.empty(len(df), dtype=int)
        for k in (1, 2, 3):
            train_m, held_m = fold_all != k, fold_all == k
            f1s = [
                macro_f1(y_all[train_m], predict_labels(p[train_m], t)) for t in grid
            ]
            sel = pick_plateau_threshold(grid, f1s)
            thr = sel["threshold"]
            pred_h = predict_labels(p[held_m], thr)
            m_h = classification_metrics(y_all[held_m], p[held_m], pred_h, thr)
            pred_h050 = predict_labels(p[held_m], 0.5)
            m_h050 = classification_metrics(y_all[held_m], p[held_m], pred_h050, 0.5)
            pooled_pred[order[held_m]] = pred_h
            per_fold.append(
                {
                    "fold": k,
                    **sel,
                    "heldout": m_h,
                    "heldout_at_0.5": m_h050,
                    "macro_f1_delta_vs_0.5": r(m_h["macro_f1"] - m_h050["macro_f1"]),
                }
            )
        m_pool = classification_metrics(y_all, p, pooled_pred, None)
        m_pool050 = classification_metrics(y_all, p, predict_labels(p, 0.5), 0.5)
        deltas = [f["macro_f1_delta_vs_0.5"] for f in per_fold]
        result["variants"][name] = {
            "per_fold": per_fold,
            "fold_thresholds": {str(f["fold"]): f["threshold"] for f in per_fold},
            "pooled_tuned": m_pool,
            "pooled_at_0.5": m_pool050,
            "pooled_macro_f1_delta_vs_0.5": r(
                m_pool["macro_f1"] - m_pool050["macro_f1"]
            ),
            "mean_per_fold_macro_f1_delta_vs_0.5": r(float(np.mean(deltas))),
            "note": "池化指标按每行所属外层折的选中阈值打预测后拼接计算；ECE 与 "
            "src/metrics.py 同口径（15 等宽箱、预测类置信度）。",
        }
    return result


def is_mixed_review(text: str) -> bool:
    """混合负评规则：长度>=40 且命中转折词，或同时命中正向与负向线索。"""
    if len(text) < MIXED_MIN_LEN:
        return False
    hit = lambda toks: any(t in text for t in toks)
    return bool(hit(TRANSITION_WORDS) or (hit(POSITIVE_CUES) and hit(NEGATIVE_CUES)))


def mixed_negative_analysis(df: pd.DataFrame, variants: dict[str, np.ndarray]) -> dict:
    """混合/非混合负评 FPR 与混合 FP 占全部 FP 比例（各变体 @0.5）。"""
    y = df["label"].to_numpy(np.int64)
    mixed = df["review"].map(is_mixed_review).to_numpy(bool)
    neg = y == 0
    out = {
        "rule": {
            "min_len": MIXED_MIN_LEN,
            "transition_words": list(TRANSITION_WORDS),
            "positive_cues": list(POSITIVE_CUES),
            "negative_cues": list(NEGATIVE_CUES),
            "definition": "len>=40 且 (命中转折词 或 同时命中正向与负向线索)",
        },
        "overall": {
            "n_mixed_all": int(mixed.sum()),
            "n_nonmixed_all": int((~mixed).sum()),
            "n_negative": int(neg.sum()),
            "n_mixed_negative": int((neg & mixed).sum()),
            "n_nonmixed_negative": int((neg & ~mixed).sum()),
        },
        "variants": {},
    }
    for name, p in variants.items():
        pred = (p >= 0.5).astype(int)
        fp = pred == 1
        fp_m = int((fp & neg & mixed).sum())
        fp_nm = int((fp & neg & ~mixed).sum())
        n_m = int((neg & mixed).sum())
        n_nm = int((neg & ~mixed).sum())
        out["variants"][name] = {
            "fp_total": int((fp & neg).sum()),
            "fp_mixed": fp_m,
            "fp_nonmixed": fp_nm,
            "n_mixed_negative": n_m,
            "n_nonmixed_negative": n_nm,
            "fpr_mixed": r(fp_m / n_m) if n_m else None,
            "fpr_nonmixed": r(fp_nm / n_nm) if n_nm else None,
            "mixed_fp_fraction": r(fp_m / (fp_m + fp_nm)) if (fp_m + fp_nm) else None,
        }
    return out


def build_near_duplicate_clusters(reviews: list[str]) -> tuple[list[list[int]], dict]:
    """近重复分组：空白归一化精确文本 + char 3–5 TF-IDF cosine>=0.9 并查集。

    仅在负类样本上构建（FPR 分析的总体）。空白归一化为去除全部空白字符。
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    norm = [re.sub(r"\s+", "", t) for t in reviews]
    n = len(norm)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    first: dict[str, int] = {}
    for i, t in enumerate(norm):
        if t in first:
            union(i, first[t])
        else:
            first[t] = i
    n_exact_groups = len(first)

    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    x = vec.fit_transform(norm)
    block = 512
    n_pairs = 0
    max_cross_cosine = 0.0
    for s in range(0, n, block):
        e = min(s + block, n)
        sims = (x[s:e] @ x.T).toarray()
        # 按全局索引取上三角并排除自身：块内位置上三角会把 (i, i) 自身
        # 当成有效对，故此处显式比较全局行列号
        off_diag = sims.copy()
        for rrow in range(e - s):
            off_diag[rrow, s + rrow] = -1.0
        max_cross_cosine = max(max_cross_cosine, float(off_diag.max()))
        mask = off_diag >= COSINE_THRESHOLD
        for rrow, jcol in np.argwhere(mask):
            gi, gj = s + int(rrow), int(jcol)
            if gj > gi:  # 每个无序对只处理一次
                union(gi, gj)
                n_pairs += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    clusters = sorted(groups.values(), key=len, reverse=True)
    sizes = [len(c) for c in clusters]
    stats = {
        "scope": "仅负类样本（FPR 分析总体）",
        "normalization": "去除全部空白字符（含全角空格）后精确匹配",
        "tfidf": "char 3–5 gram TF-IDF，cosine>=0.9 连通分量（并查集）",
        "n_rows": n,
        "n_exact_groups": n_exact_groups,
        "n_pairs_ge_threshold": n_pairs,
        "max_cross_cosine": r(max_cross_cosine),
        "n_clusters_final": len(clusters),
        "n_clusters_ge2": sum(1 for s in sizes if s >= 2),
        "n_singletons": sum(1 for s in sizes if s == 1),
        "max_cluster_size": max(sizes),
        "mean_cluster_size": r(float(np.mean(sizes))),
        "note": "若无 ≥2 行的组，cluster bootstrap 退化为逐行 bootstrap；"
        "max_cross_cosine 为跨文档（排除自身）最大余弦相似度。",
    }
    return clusters, stats


def cluster_paired_bootstrap(
    clusters: list[list[int]],
    mixed_neg: np.ndarray,
    fp_neg: np.ndarray,
    iters: int,
    seed: int,
) -> dict:
    """cluster paired bootstrap：按近重复组重采样，同一重采样下同时计算两组 FPR。

    混合 FPR − 非混合 FPR 的差值分布取 95% 百分位区间；区间下界 > 0 视为
    “混合 FPR 显著高于非混合”。
    """
    stats = []
    for rows in clusters:
        rows = np.asarray(rows)
        m = mixed_neg[rows]
        f = fp_neg[rows]
        stats.append(
            (int(m.sum()), int((f & m).sum()), int((~m).sum()), int((f & ~m).sum()))
        )
    arr = np.asarray(stats, dtype=np.float64)  # (C, 4)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    skipped = 0
    for _ in range(iters):
        picks = rng.integers(0, len(arr), size=len(arr))
        cnt = np.bincount(picks, minlength=len(arr)).astype(np.float64)
        wm = float((cnt * arr[:, 0]).sum())
        wn = float((cnt * arr[:, 2]).sum())
        if wm == 0 or wn == 0:  # 重采样中某组为空，跳过该次
            skipped += 1
            continue
        fpr_m = float((cnt * arr[:, 1]).sum()) / wm
        fpr_n = float((cnt * arr[:, 3]).sum()) / wn
        diffs.append(fpr_m - fpr_n)
    d = np.asarray(diffs)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {
        "n_iterations_requested": iters,
        "n_iterations_used": int(d.size),
        "n_iterations_skipped_empty_group": skipped,
        "seed": seed,
        "ci95_low": r(lo),
        "ci95_high": r(hi),
        "diff_mean": r(d.mean()),
        "diff_median": r(float(np.median(d))),
        "significant": bool(lo > 0),
        "note": "按组重采样（含组内全部负类行）；两组 FPR 在同一重采样下计算（paired）。",
    }


def structure_experiment_gate(mixed: dict, boot: dict) -> dict:
    """判定：混合 FP 占全部 FP >= 1/3，且混合 FPR 显著高于非混合（区间不跨 0）。"""
    prod = mixed["variants"]["dual_fallback"]
    frac = prod["mixed_fp_fraction"]
    cond_frac = frac is not None and frac >= 1.0 / 3.0
    cond_boot = bool(boot["significant"])
    return {
        "production_variant": "dual_fallback@0.5",
        "condition_1_mixed_fp_fraction": frac,
        "condition_1_threshold": r(1.0 / 3.0),
        "condition_1_pass": bool(cond_frac),
        "condition_2_bootstrap_ci95": [boot["ci95_low"], boot["ci95_high"]],
        "condition_2_pass": cond_boot,
        "allowed": bool(cond_frac and cond_boot),
    }


def fmt(v, nd=4) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def write_markdown(path: Path, data: dict) -> None:
    var_m = data["variants_at_0.5"]
    order = ["current", "reversed", "dual_avg", "current_fallback", "dual_fallback"]
    lines: list[str] = []
    ap = lines.append
    ap("# OOF 决策管线拆解分析")
    ap("")
    ap(
        f"- 数据：{data['inputs']['oof_csv']}（{data['inputs']['n_rows']} 行，"
        f"负 {data['inputs']['label_counts']['0']} / 正 {data['inputs']['label_counts']['1']}），"
        f"文本来自 train+validation；不训练模型、不访问内部 test。"
    )
    ap(
        f"- 折规模：{data['inputs']['fold_sizes']}；空 review 行数：{data['inputs']['empty_reviews']}。"
    )
    ap("")
    ap("## 1. dual_fallback 与文件 prob_positive 校验")
    ap("")
    chk = data["fallback_check"]
    ap(f"- 规则：{chk['rule']}。")
    ap(
        f"- 重建 dual_fallback 与文件 `prob_positive` 逐行对比：max|diff| = {chk['max_abs_diff']}，"
        f"mean|diff| = {chk['mean_abs_diff']}，diff>0 的行数 = {chk['n_diff_gt_0']}（应接近 0）。"
    )
    ap("")
    ap("## 2. 各变体 @ 阈值 0.5（OOF 池化，复用 src/metrics.py 口径）")
    ap("")
    ap("| 变体 | Accuracy | Macro-F1 | 负召回 | 正召回 | ECE(15箱) | FP | FN | 备注 |")
    ap("|---|---|---|---|---|---|---|---|---|")
    for name in order:
        m = var_m[name]
        note = "仅诊断" if m["diagnostic_only"] else ""
        ap(
            f"| {name} | {fmt(m['accuracy'])} | {fmt(m['macro_f1'])} | {fmt(m['negative_recall'])} "
            f"| {fmt(m['positive_recall'])} | {fmt(m['ece'])} | {m['fp']} | {m['fn']} | {note} |"
        )
    ap("")

    d = data["component_deltas"]
    ap("## 3. 组件差值与回退净收益（@0.5）")
    ap("")
    ap("| 比较 | 含义 | Macro-F1 前 | 后 | Δ | 预测改变 | 修正 | 新增错误 | 净收益 |")
    ap("|---|---|---|---|---|---|---|---|---|")
    rows = [
        ("dual_avg − current", "双顺序平均 vs 原顺序（无回退）", "dual_avg_vs_current"),
        (
            "dual_fallback − current_fallback",
            "双顺序+回退 vs 原顺序+回退",
            "dual_fallback_vs_current_fallback",
        ),
        ("current_fallback − current", "原顺序加回退的净收益", "fallback_gain_current"),
        ("dual_fallback − dual_avg", "双顺序加回退的净收益", "fallback_gain_dual"),
    ]
    for label, meaning, key in rows:
        c = d[key]
        ap(
            f"| {label} | {meaning} | {fmt(c['macro_f1_before'])} | {fmt(c['macro_f1_after'])} "
            f"| {fmt(c['macro_f1_delta'])} | {c['n_pred_changed']} | {c['corrected']} "
            f"| {c['new_errors']} | {c['net']} |"
        )
    ap("")
    ap(
        "- 协议口径：原顺序与双顺序 Macro-F1 差距不超过 0.002 时，优先更简单、更快的原顺序。"
    )
    ap("- 回退无净收益则删除（协议）。")
    ap("")

    tp = data["threshold_plateau"]["variants"]
    ap("## 4. 阈值平台（外层 fold 留出；搜索 0.45–0.60 步长 0.005，近最优容差 0.001）")
    ap("")
    ap(
        "| 变体 | fold1 阈值 | fold2 阈值 | fold3 阈值 | 池化 Macro-F1(调优) | 池化 Macro-F1(@0.5) | Δ | 各折Δ均值 |"
    )
    ap("|---|---|---|---|---|---|---|---|")
    for name in PLATEAU_VARIANTS:
        v = tp[name]
        th = v["fold_thresholds"]
        ap(
            f"| {name} | {fmt(th['1'])} | {fmt(th['2'])} | {fmt(th['3'])} "
            f"| {fmt(v['pooled_tuned']['macro_f1'])} | {fmt(v['pooled_at_0.5']['macro_f1'])} "
            f"| {fmt(v['pooled_macro_f1_delta_vs_0.5'])} | {fmt(v['mean_per_fold_macro_f1_delta_vs_0.5'])} |"
        )
    ap("")
    ap("### dual_fallback 各折明细")
    ap("")
    ap(
        "| fold | 选中阈值 | 平台范围 | 训练折最优 F1 | 留出折 F1(调优) | 留出折 F1(@0.5) | Δ |"
    )
    ap("|---|---|---|---|---|---|---|")
    for f in tp["dual_fallback"]["per_fold"]:
        ap(
            f"| {f['fold']} | {fmt(f['threshold'])} | [{fmt(f['plateau_lo'])}, {fmt(f['plateau_hi'])}] "
            f"| {fmt(f['best_train_macro_f1'])} | {fmt(f['heldout']['macro_f1'])} "
            f"| {fmt(f['heldout_at_0.5']['macro_f1'])} | {fmt(f['macro_f1_delta_vs_0.5'])} |"
        )
    ap("")

    mx = data["mixed_negative"]
    ov = mx["overall"]
    ap("## 5. 混合负评（@0.5，规则见 JSON）")
    ap("")
    ap(
        f"- 全体：混合 {ov['n_mixed_all']} / 非混合 {ov['n_nonmixed_all']}；"
        f"负类：混合 {ov['n_mixed_negative']} / 非混合 {ov['n_nonmixed_negative']}。"
    )
    ap("")
    ap("| 变体 | FP 总数 | 混合 FP | 非混合 FP | 混合FPR | 非混合FPR | 混合FP占比 |")
    ap("|---|---|---|---|---|---|---|")
    for name in order:
        v = mx["variants"][name]
        ap(
            f"| {name} | {v['fp_total']} | {v['fp_mixed']} | {v['fp_nonmixed']} "
            f"| {fmt(v['fpr_mixed'])} | {fmt(v['fpr_nonmixed'])} | {fmt(v['mixed_fp_fraction'])} |"
        )
    ap("")

    cl = data["near_duplicate_clusters"]
    bt = data["cluster_bootstrap"]
    ap("## 6. 近重复分组与 cluster paired bootstrap（dual_fallback@0.5）")
    ap("")
    ap(f"- 分组：{cl['normalization']}；{cl['tfidf']}；范围：{cl['scope']}。")
    ap(
        f"- 负类 {cl['n_rows']} 行 → 精确组 {cl['n_exact_groups']}，cosine≥{COSINE_THRESHOLD} "
        f"跨文档合并对 {cl['n_pairs_ge_threshold']}（跨文档最大 cosine {fmt(cl['max_cross_cosine'])}），"
        f"最终组数 {cl['n_clusters_final']}"
        f"（≥2 行的组 {cl['n_clusters_ge2']}，最大组 {cl['max_cluster_size']} 行）。"
    )
    if cl["n_clusters_ge2"] == 0:
        ap(
            "- 未发现任何 ≥2 行的近重复组（精确文本与 cosine≥0.9 均无），"
            "cluster bootstrap 实际退化为逐行 bootstrap，两组 FPR 差值的置信区间仍有效。"
        )
    ap(
        f"- Bootstrap：{bt['n_iterations_used']} 次（seed={bt['seed']}，组重采样、两组同批计算）。"
    )
    ap(
        f"- 混合FPR − 非混合FPR：均值 {fmt(bt['diff_mean'])}，95% CI "
        f"[{fmt(bt['ci95_low'])}, {fmt(bt['ci95_high'])}]，区间{'不跨 0' if bt['significant'] else '跨 0'}。"
    )
    ap("")

    g = data["structure_experiment_gate"]
    ap("## 7. 结论")
    ap("")
    c = d["dual_fallback_vs_current_fallback"]
    ap(
        f"1. **原顺序 vs 双顺序**：无回退 ΔMacro-F1 = {fmt(d['dual_avg_vs_current']['macro_f1_delta'])}，"
        f"带回退 ΔMacro-F1 = {fmt(c['macro_f1_delta'])}（协议：差距 ≤ 0.002 优先原顺序）。"
    )
    ap(
        f"2. **回退净收益**：原顺序 {fmt(d['fallback_gain_current']['macro_f1_delta'])} "
        f"（净 {d['fallback_gain_current']['net']} 条），双顺序 {fmt(d['fallback_gain_dual']['macro_f1_delta'])} "
        f"（净 {d['fallback_gain_dual']['net']} 条）。"
    )
    best_gain = max(
        tp[name]["pooled_macro_f1_delta_vs_0.5"] for name in PLATEAU_VARIANTS
    )
    ap(
        f"3. **阈值初筛价值**：外层折调优相对固定 0.5 的池化 ΔMacro-F1 最大为 {fmt(best_gain)}；"
        f"按协议 0.005 才算提升、0.010 才算显著，当前数值"
        f"{'达到提升线' if best_gain >= 0.005 else '未达到协议提升线（初筛价值有限）'}。"
    )
    ap(
        f"4. **结构实验启动**：混合 FP 占比 {fmt(g['condition_1_mixed_fp_fraction'])}"
        f"（门槛 1/3，{'通过' if g['condition_1_pass'] else '未通过'}）；bootstrap 95% CI "
        f"[{fmt(bt['ci95_low'])}, {fmt(bt['ci95_high'])}]（{'不跨 0，通过' if g['condition_2_pass'] else '跨 0，未通过'}）"
        f" → **{'允许启动' if g['allowed'] else '不允许启动'}** 分句末段二次前向实验。"
    )
    ap("")
    ap("> 本分析只读 OOF 产物，未据此修改模型、阈值或协议。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OOF 决策管线拆解分析（只读复用现有 OOF）"
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, inputs_info = load_inputs()
    variants, fallback_check = build_variants(df)
    y = df["label"].to_numpy(np.int64)

    comp = {
        "dual_avg_vs_current": component_delta(
            y, variants["current"], variants["dual_avg"]
        ),
        "dual_fallback_vs_current_fallback": component_delta(
            y, variants["current_fallback"], variants["dual_fallback"]
        ),
        "fallback_gain_current": component_delta(
            y, variants["current"], variants["current_fallback"]
        ),
        "fallback_gain_dual": component_delta(
            y, variants["dual_avg"], variants["dual_fallback"]
        ),
    }

    plateau = threshold_plateau_analysis(df, variants)
    mixed = mixed_negative_analysis(df, variants)

    # 结构实验判定基于生产管线 dual_fallback@0.5 的 FP
    prod_pred = (variants["dual_fallback"] >= 0.5).astype(int)
    neg = y == 0
    mixed_all = df["review"].map(is_mixed_review).to_numpy(bool)
    # 聚类行号对应负类子集，mask 需同步取负类子集
    mixed_neg = mixed_all[neg]
    fp_neg = ((prod_pred == 1) & neg)[neg]
    reviews_neg = df.loc[neg, "review"].tolist()
    clusters, cluster_stats = build_near_duplicate_clusters(reviews_neg)
    boot = cluster_paired_bootstrap(
        clusters, mixed_neg, fp_neg, BOOTSTRAP_ITERS, BOOTSTRAP_SEED
    )
    gate = structure_experiment_gate(mixed, boot)

    report = {
        "inputs": inputs_info,
        "fallback_check": fallback_check,
        "variants_at_0.5": variant_report(df, variants),
        "component_deltas": comp,
        "threshold_plateau": plateau,
        "mixed_negative": mixed,
        "near_duplicate_clusters": cluster_stats,
        "cluster_bootstrap": boot,
        "structure_experiment_gate": gate,
        "notes": {
            "boundary": "仅复用 OOF 产物；未训练模型，未读取内部 test。",
            "protocol": "docs/DECISION_PIPELINE_PROTOCOL.md",
            "metrics": "Accuracy/Macro-F1/召回/ECE 复用 code/src/metrics.py；池化逐行阈值场景的 ECE 用同口径本地实现。",
        },
    }
    json_path = out_dir / "oof_analysis.json"
    md_path = out_dir / "oof_analysis.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(md_path, report)

    v = report["variants_at_0.5"]
    print(
        f"n={inputs_info['n_rows']} "
        f"current F1={v['current']['macro_f1']:.4f} dual_avg F1={v['dual_avg']['macro_f1']:.4f} "
        f"current_fb F1={v['current_fallback']['macro_f1']:.4f} dual_fb F1={v['dual_fallback']['macro_f1']:.4f} "
        f"reversed(诊断) F1={v['reversed']['macro_f1']:.4f}"
    )
    print(
        f"fallback_check max|diff|={fallback_check['max_abs_diff']} n>0={fallback_check['n_diff_gt_0']}"
    )
    tp = plateau["variants"]["dual_fallback"]
    print(
        f"dual_fallback 阈值平台: thresholds={tp['fold_thresholds']} "
        f"pooled ΔF1 vs 0.5={tp['pooled_macro_f1_delta_vs_0.5']:+.4f}"
    )
    mx = mixed["variants"]["dual_fallback"]
    print(
        f"混合负评(dual_fallback@0.5): 混合FP={mx['fp_mixed']}/{mx['fp_total']} "
        f"占比={mx['mixed_fp_fraction']:.4f} FPR 混合={mx['fpr_mixed']:.4f} 非混合={mx['fpr_nonmixed']:.4f}"
    )
    print(
        f"bootstrap 95% CI=[{boot['ci95_low']}, {boot['ci95_high']}] "
        f"significant={boot['significant']} → 结构实验 {'允许' if gate['allowed'] else '不允许'}启动"
    )
    print(f"输出: {json_path}")
    print(f"输出: {md_path}")
    print("ANALYZE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
