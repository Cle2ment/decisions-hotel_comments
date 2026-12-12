"""build_report_stats 统计函数针对性测试。

覆盖：Wilson CI、批量（bootstrap）指标与 src 口径一致性、可靠性分箱、
风险—覆盖、先验重加权（加权指标）、配对 bootstrap 差值显著性与 120 条 MDE。
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import expected_calibration_error, macro_f1

# scripts/ 不在 ty 的 first-party 搜索路径内，改用 importlib 按文件路径加载；
# 模块自身会把 src/ 插入 sys.path，供其内部 `from metrics import ...` 使用。
_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_report_stats.py"
_spec = importlib.util.spec_from_file_location("build_report_stats", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None, f"无法加载 {_SCRIPT_PATH}"
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

accuracy_batch = _module.accuracy_batch
brier_score = _module.brier_score
confusion_matrix = _module.confusion_matrix
ece_batch = _module.ece_batch
load_predictions_csv = _module.load_predictions_csv
macro_f1_batch = _module.macro_f1_batch
mde_120 = _module.mde_120
negative_log_likelihood = _module.negative_log_likelihood
paired_macro_f1_bootstrap = _module.paired_macro_f1_bootstrap
prior_reweight_metrics = _module.prior_reweight_metrics
recall_batch = _module.recall_batch
reliability_bins = _module.reliability_bins
risk_coverage_points = _module.risk_coverage_points
verify_alignment = _module.verify_alignment
wilson_interval = _module.wilson_interval


def _close(a, b, tol=1e-12):
    assert math.isclose(a, b, rel_tol=0, abs_tol=tol), f"{a} != {b}"


# --------------------------------------------------------------- Wilson CI


def test_wilson_interval_hand_computed_z2():
    # z=2, n=10, k=5：center=(0.5+4/20)/1.4=0.5，half=2*sqrt(0.025+0.01)/1.4
    lo, hi = wilson_interval(5, 10, z=2.0)
    half = 2 * math.sqrt(0.025 + 0.01) / 1.4
    _close(lo, 0.5 - half)
    _close(hi, 0.5 + half)


def test_wilson_interval_edges_and_bounds():
    lo, hi = wilson_interval(0, 10, z=2.0)
    assert lo == 0.0
    _close(hi, 2.0 / 7.0)  # center=half=(4/20)/1.4=1/7
    lo, hi = wilson_interval(10, 10, z=2.0)
    assert hi == 1.0
    _close(lo, 5.0 / 7.0)
    lo, hi = wilson_interval(30, 100)
    assert 0.0 <= lo <= 0.3 <= hi <= 1.0
    lo_s, hi_s = wilson_interval(3, 10)
    assert (hi_s - lo_s) > (hi - lo), "样本量越大区间应越窄"


def test_wilson_interval_rejects_bad_input():
    with pytest.raises(ValueError, match="n 必须"):
        wilson_interval(1, 0)
    with pytest.raises(ValueError, match="k 必须位于"):
        wilson_interval(11, 10)


# --------------------------------------------------------------- 批量指标


def test_macro_f1_batch_matches_scalar():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(6, 40))
    pred = rng.integers(0, 2, size=(6, 40))
    got = macro_f1_batch(y, pred)
    assert got.shape == (6,)
    for i in range(6):
        _close(got[i], macro_f1(y[i], pred[i]))


def test_macro_f1_batch_missing_class_is_zero():
    # 行内只有 y=1：类别 0 的 F1 记 0，与 metrics.macro_f1 口径一致
    y = np.array([[1, 1, 1, 1]])
    pred = np.array([[1, 1, 0, 1]])
    _close(macro_f1_batch(y, pred)[0], macro_f1(y[0], pred[0]))


def test_accuracy_and_recall_batch():
    y = np.array([[1, 0, 1, 1], [0, 0, 1, 0]])
    pred = np.array([[1, 1, 1, 0], [0, 1, 1, 0]])
    assert np.allclose(accuracy_batch(y, pred), [0.5, 0.75])
    assert np.allclose(recall_batch(y, pred, 1), [2 / 3, 1.0])
    assert np.allclose(recall_batch(y, pred, 0), [0.0, 2 / 3])
    assert np.isnan(recall_batch(np.array([[1, 1]]), np.array([[1, 1]]), 0)[0]), (
        "行内无负类样本时召回记 NaN"
    )


def test_ece_batch_matches_scalar_and_two_bin_case():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=(4, 50))
    p = rng.random((4, 50))
    got = ece_batch(y, p, n_bins=15)
    for i in range(4):
        _close(got[i], expected_calibration_error(y[i], p[i], n_bins=15))
    # 手算两箱用例（与 test_metrics.py 相同）：ECE = |1 - 0.75| = 0.25
    ece = ece_batch(
        np.array([[1, 1, 0, 0]]), np.array([[0.9, 0.6, 0.4, 0.1]]), n_bins=2
    )
    _close(ece[0], 0.25)


# --------------------------------------------------------------- 可靠性分箱


def test_reliability_bins_consistency():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=300)
    p = rng.random(300)
    bins = reliability_bins(y, p, n_bins=15)
    assert len(bins) == 15
    assert sum(b["count"] for b in bins) == 300
    assert bins[0]["bin_lo"] == 0.0
    assert bins[-1]["bin_hi"] == 1.0
    # 从分箱重算 ECE 与 src 函数一致（空箱跳过）
    ece_from_bins = sum(
        (b["count"] / 300) * abs(b["gap"]) for b in bins if b["count"] > 0
    )
    _close(ece_from_bins, expected_calibration_error(y, p, n_bins=15))


# --------------------------------------------------------------- Brier / NLL


def test_brier_and_nll_hand_cases():
    _close(brier_score([1, 0], [1.0, 0.0]), 0.0, tol=1e-15)
    _close(brier_score([1, 0], [0.5, 0.5]), 0.25)
    _close(negative_log_likelihood([1, 0], [0.5, 0.5]), math.log(2))
    # 过度自信的错误概率：clip 保证 NLL 有限，量级为 -log(eps) ≈ 27.63
    # （clip 后 1-(1-eps) 存在双舍入，不按精确值断言）
    nll = negative_log_likelihood([1, 0], [0.0, 1.0])
    assert math.isfinite(nll)
    assert abs(nll - math.log(1e12)) < 1e-3


# --------------------------------------------------------------- 混淆矩阵与先验重加权


def _cm_vectors():
    # 混淆矩阵 [[tn=8, fp=2], [fn=1, tp=9]]，n=20，经验正类先验 0.5
    y = np.array([0] * 10 + [1] * 10)
    pred = np.array([0] * 8 + [1] * 2 + [0] * 1 + [1] * 9)
    return y, pred


def test_confusion_matrix_layout():
    y, pred = _cm_vectors()
    assert confusion_matrix(y, pred).tolist() == [[8, 2], [1, 9]]


def test_prior_reweight_at_empirical_prior_matches_unweighted():
    y, pred = _cm_vectors()
    cm = confusion_matrix(y, pred)
    res = prior_reweight_metrics(cm, 0.5)  # 目标先验 = 经验先验 → 权重全 1
    _close(res["weight_positive"], 1.0)
    _close(res["weight_negative"], 1.0)
    _close(res["weighted_accuracy"], 17 / 20)
    _close(res["weighted_macro_f1"], macro_f1(y, pred))
    _close(res["weighted_negative_recall"], 0.8)
    _close(res["weighted_positive_recall"], 0.9)


def test_prior_reweight_recalls_invariant():
    cm = np.array([[8, 2], [1, 9]])
    base = prior_reweight_metrics(cm, 0.5)
    for target in (0.6, 0.7):
        res = prior_reweight_metrics(cm, target)
        _close(res["weighted_negative_recall"], base["weighted_negative_recall"])
        _close(res["weighted_positive_recall"], base["weighted_positive_recall"])


def test_prior_reweight_7030_hand_computed():
    cm = np.array([[8, 2], [1, 9]])
    res = prior_reweight_metrics(cm, 0.7)
    _close(res["weight_positive"], 1.4)
    _close(res["weight_negative"], 0.6)
    # 加权 Accuracy = (0.6*8 + 1.4*9) / 20 = 0.87（手算闭式）
    _close(res["weighted_accuracy"], 0.87)
    # 加权 Macro-F1 闭式：仅 precision 变化
    prec1 = 1.4 * 9 / (1.4 * 9 + 0.6 * 2)
    f1_pos = 2 * prec1 * 0.9 / (prec1 + 0.9)
    prec0 = 0.6 * 8 / (0.6 * 8 + 1.4 * 1)
    rec0 = 0.8
    f1_neg = 2 * prec0 * rec0 / (prec0 + rec0)
    _close(res["weighted_macro_f1"], (f1_neg + f1_pos) / 2)


def test_prior_reweight_rejects_bad_input():
    with pytest.raises(ValueError, match="target_pos_prior"):
        prior_reweight_metrics(np.array([[8, 2], [1, 9]]), 1.0)
    with pytest.raises(ValueError, match="经验先验"):
        prior_reweight_metrics(np.array([[0, 0], [5, 5]]), 0.5)
    with pytest.raises(ValueError, match="2x2"):
        prior_reweight_metrics(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0.5)


# --------------------------------------------------------------- 风险—覆盖


def test_risk_coverage_hand_case():
    # conf = max(p,1-p) 降序恰为原顺序；前 3 条全对，后 3 条含 1 FP + 1 FN
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.95, 0.90, 0.15, 0.70, 0.40, 0.45])
    # pred = [1,1,0,1,0,0]
    rows = risk_coverage_points(y, p, coverages=(0.5, 1.0), n_boot=200, seed=0)
    assert len(rows) == 2
    r50, r100 = rows
    assert r50["k"] == 3 and r100["k"] == 6
    _close(r50["accuracy"], 1.0)
    assert r50["fp"] == 0 and r50["fn"] == 0
    _close(r50["macro_f1"], 1.0)
    _close(r100["accuracy"], 4 / 6)
    assert r100["fp"] == 1 and r100["fn"] == 1
    _close(r100["negative_recall"], 2 / 3)
    _close(r100["positive_recall"], 2 / 3)
    _close(r100["error_rate"], 2 / 6)
    for r in rows:
        # 随机拒答常数基线：期望 Accuracy/Error 与全量一致
        _close(r["random_baseline_accuracy"], 4 / 6)
        _close(r["random_baseline_error_rate"], 1 / 3)
        assert 0.0 <= r["random_baseline_ece_mc"] <= 0.5
        # bootstrap CI 覆盖点估计
        assert r["accuracy_ci95"][0] <= r["accuracy"] <= r["accuracy_ci95"][1]
        assert r["accuracy_ci95"][0] <= r["accuracy_ci95"][1]


# --------------------------------------------------------------- 配对 bootstrap


def test_paired_bootstrap_significance_flags():
    rng = np.random.default_rng(4)
    n = 500
    y = rng.integers(0, 2, size=n)
    pred_perfect = y.copy()
    flip = rng.random(n) < 0.3
    pred_worse = np.where(flip, 1 - y, y)
    preds = {
        "fusion": pred_perfect,
        "laya_j": pred_worse,
        "baseline": pred_perfect.copy(),
    }
    out = paired_macro_f1_bootstrap(y, preds, n_boot=300, seed=5)
    assert out["n_samples"] == n
    comp = {d["comparison"]: d for d in out["deltas"]}
    # 完全相同的两个模型：差值恒 0 → CI 含 0
    same = comp["fusion - baseline"]
    assert same["includes_zero"] is True
    _close(same["delta_point"], 0.0)
    # 完美 vs 30% 翻转：差值显著为正
    better = comp["fusion - laya_j"]
    assert better["includes_zero"] is False
    assert better["delta_point"] > 0
    assert better["p_delta_gt0"] == 1.0


def test_paired_bootstrap_reproducible():
    rng = np.random.default_rng(6)
    n = 200
    y = rng.integers(0, 2, size=n)
    pred = rng.integers(0, 2, size=n)
    preds = {"fusion": pred, "laya_j": pred.copy(), "baseline": pred.copy()}
    a = paired_macro_f1_bootstrap(y, preds, n_boot=100, seed=7)
    b = paired_macro_f1_bootstrap(y, preds, n_boot=100, seed=7)
    assert a["deltas"][0]["ci95_lo"] == b["deltas"][0]["ci95_lo"]
    assert a["deltas"][0]["ci95_hi"] == b["deltas"][0]["ci95_hi"]


# --------------------------------------------------------------- 120 条 MDE


def test_mde_120_paired_and_reproducible():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.integers(0, 2, size=n)
    pred_good = y.copy()
    flip = rng.random(n) < 0.5
    pred_bad = np.where(flip, 1 - y, y)
    preds = {"fusion": pred_good, "laya_j": pred_bad, "baseline": pred_good.copy()}
    out = mde_120(y, preds, n_draw=120, n_boot=500, seed=11)
    assert out["n_draw"] == 120 and out["n_boot"] == 500
    # 两个完全相同的模型：Δ 恒 0
    d_same = next(d for d in out["deltas"] if d["comparison"] == "fusion - baseline")
    assert d_same["p_delta_eq0"] == 1.0
    assert d_same["includes_zero"] is True
    # 完美 vs 50% 翻转：Δ>0 占 100%
    d_good = next(d for d in out["deltas"] if d["comparison"] == "fusion - laya_j")
    assert d_good["p_delta_gt0"] == 1.0
    assert d_good["includes_zero"] is False
    # 绝对区间覆盖点估计
    for m in out["models"].values():
        assert m["macro_f1_ci95"][0] <= m["macro_f1_point"] <= m["macro_f1_ci95"][1]
    # 同 seed 可复现
    out2 = mde_120(y, preds, n_draw=120, n_boot=500, seed=11)
    assert out2["deltas"][0]["ci95_lo"] == out["deltas"][0]["ci95_lo"]
    assert out2["deltas"][1]["p_delta_gt0"] == out["deltas"][1]["p_delta_gt0"]


def test_mde_120_rejects_bad_draw():
    y = np.array([0, 1, 1])
    preds = {"fusion": y, "laya_j": y, "baseline": y}
    with pytest.raises(ValueError, match="n_draw"):
        mde_120(y, preds, n_draw=4)


# --------------------------------------------------------------- 预测加载与对齐


def _write_pred_csv(tmp_path, name, ids, labels, probs, prediction=None, correct=None):
    probs_arr = np.asarray(probs, dtype=float)
    pred = (probs_arr >= 0.5).astype(int)
    df = pd.DataFrame(
        {
            "id": ids,
            "label": labels,
            "prob_positive": probs,
            "prediction": prediction if prediction is not None else pred,
            "correct": (
                correct
                if correct is not None
                else (pred == np.asarray(labels, dtype=int)).astype(int)
            ),
        }
    )
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_load_predictions_csv_roundtrip(tmp_path):
    path = _write_pred_csv(
        tmp_path, "pred.csv", ["a", "b", "c"], [1, 0, 1], [0.9, 0.2, 0.4]
    )
    t = load_predictions_csv(path)
    assert t["ids"] == ["a", "b", "c"]
    assert t["pred"].tolist() == [1, 0, 0]  # 0.4 < 0.5 → 负类
    assert t["label"].tolist() == [1, 0, 1]


def test_load_predictions_csv_rejects_inconsistent_prediction(tmp_path):
    path = _write_pred_csv(
        tmp_path, "pred.csv", ["a", "b"], [1, 0], [0.9, 0.2], prediction=[0, 0]
    )
    with pytest.raises(ValueError, match="prediction"):
        load_predictions_csv(path)


def test_load_predictions_csv_rejects_inconsistent_correct(tmp_path):
    # pred==label = [1,1]，correct 列写成 [0,1] → 不一致
    path = _write_pred_csv(
        tmp_path, "pred.csv", ["a", "b"], [1, 0], [0.9, 0.2], correct=[0, 1]
    )
    with pytest.raises(ValueError, match="correct"):
        load_predictions_csv(path)


def test_load_predictions_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": ["a"], "label": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="缺少列"):
        load_predictions_csv(path)


def _table(ids, labels, probs):
    probs_arr = np.asarray(probs, dtype=float)
    return {
        "path": "x",
        "ids": list(ids),
        "label": np.asarray(labels, dtype=np.int64),
        "prob_positive": probs_arr,
        "pred": (probs_arr >= 0.5).astype(np.int64),
    }


def test_verify_alignment_reorders_to_fusion_order():
    base = _table(["a", "b", "c"], [1, 0, 1], [0.9, 0.2, 0.4])
    shuffled = _table(["c", "a", "b"], [1, 1, 0], [0.4, 0.9, 0.2])
    tables = {"fusion": base, "laya_j": shuffled}
    info = verify_alignment(tables)
    assert info["reordered_to_fusion_order"] == ["laya_j"]
    assert info["labels_match"] is True
    assert tables["laya_j"]["label"].tolist() == [1, 0, 1]
    assert tables["laya_j"]["prob_positive"].tolist() == [0.9, 0.2, 0.4]


def test_verify_alignment_rejects_label_mismatch():
    base = _table(["a", "b", "c"], [1, 0, 1], [0.9, 0.2, 0.4])
    bad = _table(["a", "b", "c"], [0, 0, 1], [0.9, 0.2, 0.4])
    with pytest.raises(ValueError, match="label"):
        verify_alignment({"fusion": base, "baseline": bad})


def test_verify_alignment_rejects_id_set_mismatch():
    base = _table(["a", "b", "c"], [1, 0, 1], [0.9, 0.2, 0.4])
    other = _table(["a", "b", "d"], [1, 0, 1], [0.9, 0.2, 0.4])
    with pytest.raises(ValueError, match="id 集合"):
        verify_alignment({"fusion": base, "baseline": other})
