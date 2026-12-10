"""Platt fallback 校准测试：PlattCalibrator/apply/OOF 与 fit_platt_fallback 脚本。

只覆盖校准器与脚本本身的正确性；fusion fallback_only 作用域见
tests/test_fusion.py。小数据 CPU，全程不接触 test。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_sentiment.calibration import (
    PlattCalibrator,
    apply_isotonic,
    fit_platt,
    load_isotonic,
    platt_oof_probs,
    save_isotonic,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = CODE_ROOT / "scripts" / "fit_platt_fallback.py"


def sample_data(n_per_class=12):
    """确定性小数据：正类概率整体偏高（Platt 可单调拉伸）。"""
    rng = np.arange(n_per_class, dtype=np.float64)
    pos = 0.55 + 0.4 * rng / max(n_per_class - 1, 1)  # 0.55..0.95
    neg = 0.05 + 0.4 * rng / max(n_per_class - 1, 1)  # 0.05..0.45
    return np.concatenate([pos, neg]), np.array([1] * n_per_class + [0] * n_per_class)


# ---------------------------------------------------------------- PlattCalibrator


def test_platt_fit_predict_monotone_bounded_and_matches_manual_lr():
    """predict 输出 [0,1] 且随输入单调；与手动 logit+LR 参考实现一致。"""
    from sklearn.linear_model import LogisticRegression

    probs, labels = sample_data()
    model = fit_platt(probs, labels)
    grid = np.linspace(0.0, 1.0, 21)
    out = model.predict(grid)
    assert out.shape == (21,)
    assert np.all((0.0 <= out) & (out <= 1.0))
    assert np.all(np.diff(out) >= -1e-9)  # LR 系数为正 → 单调不减
    assert model.predict([0.05])[0] < model.predict([0.95])[0]
    # p=0/1 不产生无穷（内部 clip）
    np.testing.assert_allclose(out[0], model.predict([0.0])[0], rtol=1e-12)
    np.testing.assert_allclose(out[-1], model.predict([1.0])[0], rtol=1e-12)

    # 独立参考：logit 变换后拟合同超参 LR
    from hotel_sentiment.calibration import _logit_clip

    z = _logit_clip(np.asarray(probs, dtype=np.float64)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, max_iter=2000, random_state=13).fit(z, labels)
    ref = lr.predict_proba(_logit_clip(grid).reshape(-1, 1))[:, 1]
    np.testing.assert_allclose(out, ref, rtol=1e-9)
    # fit_platt 与直接 .fit 等价
    direct = PlattCalibrator().fit(probs, labels)
    np.testing.assert_allclose(out, direct.predict(grid), rtol=1e-12)


def test_platt_apply_isotonic_compat_and_save_load_roundtrip(tmp_path):
    """apply_isotonic 按鸭子类型调用 predict；save/load 后预测逐位一致。"""
    probs, labels = sample_data()
    model = fit_platt(probs, labels)
    grid = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(
        apply_isotonic(model, grid), np.clip(model.predict(grid), 0.0, 1.0), rtol=1e-12
    )
    path = save_isotonic(model, tmp_path / "platt_fallback.joblib")
    loaded = load_isotonic(path)
    assert isinstance(loaded, PlattCalibrator)
    np.testing.assert_allclose(loaded.predict(grid), model.predict(grid), rtol=1e-12)
    np.testing.assert_allclose(
        apply_isotonic(loaded, grid), apply_isotonic(model, grid), rtol=1e-12
    )


@pytest.mark.parametrize(
    "probs, labels, match",
    [
        ([], [], "形状不匹配或为空"),
        ([0.5, 0.6], [1], "形状不匹配或为空"),
        ([1.5], [1], r"\[0, 1\]"),
        ([0.5], [2], "0/1"),
    ],
)
def test_platt_fit_rejects_invalid(probs, labels, match):
    with pytest.raises(ValueError, match=match):
        fit_platt(probs, labels)


def test_platt_predict_rejects_unfitted_and_invalid():
    with pytest.raises(ValueError, match="尚未 fit"):
        PlattCalibrator().predict([0.5])
    model = fit_platt([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError, match="为空"):
        model.predict([])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.predict([1.2])


def test_platt_oof_probs_shape_determinism_and_matches_per_fold():
    """OOF：形状/范围/确定性，且与相同 StratifiedKFold 手动逐折拟合一致。"""
    from sklearn.model_selection import StratifiedKFold

    probs, labels = sample_data(n_per_class=8)
    oof1 = platt_oof_probs(probs, labels, n_splits=4, seed=42)
    oof2 = platt_oof_probs(probs, labels, n_splits=4, seed=42)
    assert oof1.shape == probs.shape
    assert np.all((0.0 <= oof1) & (oof1 <= 1.0))
    assert not np.isnan(oof1).any()
    np.testing.assert_array_equal(oof1, oof2)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    ref = np.full(probs.shape, np.nan)
    for train_idx, held_idx in skf.split(probs.reshape(-1, 1), labels):
        m = fit_platt(probs[train_idx], labels[train_idx])
        ref[held_idx] = m.predict(probs[held_idx])
    np.testing.assert_allclose(oof1, ref, rtol=1e-12)


def test_platt_oof_probs_rejects_bad_folds_and_class_count():
    probs, labels = sample_data()
    with pytest.raises(ValueError, match="n_splits"):
        platt_oof_probs(probs, labels, n_splits=1)
    probs2 = np.linspace(0.1, 0.9, 7)
    labels2 = [1, 1, 1, 0, 0, 0, 0]  # 正类只有 3 条 < 5 折
    with pytest.raises(ValueError, match="分层"):
        platt_oof_probs(probs2, labels2, n_splits=5)


# ---------------------------------------------------------------- fit 脚本


def write_inputs(
    tmp_path,
    laya_name="validation_predictions.csv",
    base_name="baseline_validation.csv",
):
    """构造 Laya/baseline 两份对齐的逐条预测 CSV（20 行，确定性）。

    前 10 行 Laya 高置信（conf=0.95>=0.9，不回退）且判对；后 10 行低置信
    （conf=0.8<0.9，走 baseline 回退），两类各 5 条支撑分层 5 折；
    baseline 概率系统性偏置（正类偏低），使 Platt 校准前后指标可分。
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    labels = np.array([1, 0] * 10)
    laya_p = np.empty(20, dtype=np.float64)
    laya_p[:10] = np.where(labels[:10] == 1, 0.95, 0.05)  # conf=0.95 → 不回退
    laya_p[10:] = np.where(labels[10:] == 1, 0.8, 0.2)  # conf=0.8 → 回退
    base_p = np.clip(np.where(labels == 1, 0.7, 0.3), 0.02, 0.98)
    ids = [f"v-{i:03d}" for i in range(20)]
    laya = pd.DataFrame({"id": ids, "label": labels, "prob_positive": laya_p})
    base = pd.DataFrame({"id": ids, "label": labels, "prob_positive": base_p})
    laya_path = tmp_path / laya_name
    base_path = tmp_path / base_name
    laya.to_csv(laya_path, index=False, encoding="utf-8")
    base.to_csv(base_path, index=False, encoding="utf-8")
    return laya_path, base_path, labels, laya_p, base_p


def run_script(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=CODE_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_fit_platt_fallback_script_writes_model_metrics_and_config(tmp_path):
    laya_csv, base_csv, labels, laya_p, base_p = write_inputs(tmp_path)
    out_dir = tmp_path / "out"
    result = run_script(
        "--laya-predictions",
        str(laya_csv),
        "--baseline-predictions",
        str(base_csv),
        "--confidence-threshold",
        "0.9",
        "--out-dir",
        str(out_dir),
    )
    assert result.returncode == 0, result.stderr
    assert "FIT PLATT FALLBACK OK" in result.stdout

    model_path = out_dir / "platt_fallback.joblib"
    assert model_path.exists()
    model = load_isotonic(model_path)
    assert isinstance(model, PlattCalibrator)

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["method"] == "platt"
    assert config["calibration_scope"] == "fallback_only"
    assert config["confidence_threshold"] == 0.9
    assert config["lr_params"] == {"C": 10.0, "max_iter": 2000, "random_state": 13}
    assert config["n_samples"] == len(labels)
    assert config["n_fallback"] == int((np.maximum(laya_p, 1 - laya_p) < 0.9).sum())

    # 与测试侧独立复算一致（对齐 + 仅校准回退行的整体口径）
    from hotel_sentiment.metrics import compute_metrics

    conf = np.maximum(laya_p, 1.0 - laya_p)
    mask = conf < 0.9
    assert mask.any()
    oof_sub = platt_oof_probs(base_p[mask], labels[mask], n_splits=5, seed=42)
    fused_cal = laya_p.copy()
    fused_cal[mask] = oof_sub  # 仅校准回退行
    ref = compute_metrics(labels, fused_cal)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for section in ("oof_raw", "oof_calibrated", "fallback_raw", "fallback_calibrated"):
        for key in ("accuracy", "macro_f1", "ece"):
            assert key in metrics[section], (section, key)
    assert metrics["oof_calibrated"]["ece"] == pytest.approx(ref["ece"], abs=1e-12)
    assert metrics["oof_calibrated"]["macro_f1"] == pytest.approx(
        ref["macro_f1"], abs=1e-12
    )
    assert metrics["artifacts"]["model"].endswith("platt_fallback.joblib")
    # 最终模型 = 全部回退子集上的 full fit
    grid = np.linspace(0.0, 1.0, 11)
    ref_full = fit_platt(base_p[mask], labels[mask])
    np.testing.assert_allclose(
        apply_isotonic(model, grid), ref_full.predict(grid), rtol=1e-9
    )


def test_fit_platt_fallback_mask_boundary_excludes_conf_eq_threshold(tmp_path):
    """mask 边界：confidence == threshold 不回退（< 严格），==0.9 行不被校准。"""
    # 6 行恰好 conf=0.9（p=0.9/0.1）不回退；10 行 conf=0.8 回退（两类各 5 条）
    labels = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    laya_p = np.empty(16, dtype=np.float64)
    laya_p[:6] = np.where(labels[:6] == 1, 0.9, 0.1)  # conf=0.9 → 不回退
    laya_p[6:] = np.where(labels[6:] == 1, 0.8, 0.2)  # conf=0.8 → 回退
    base_p = np.clip(np.where(labels == 1, 0.8, 0.2), 0.02, 0.98)
    ids = [f"v-{i:03d}" for i in range(16)]
    laya_path = tmp_path / "validation_predictions.csv"
    base_path = tmp_path / "baseline_validation.csv"
    pd.DataFrame({"id": ids, "label": labels, "prob_positive": laya_p}).to_csv(
        laya_path, index=False
    )
    pd.DataFrame({"id": ids, "label": labels, "prob_positive": base_p}).to_csv(
        base_path, index=False
    )
    out_dir = tmp_path / "out"
    result = run_script(
        "--laya-predictions",
        str(laya_path),
        "--baseline-predictions",
        str(base_path),
        "--out-dir",
        str(out_dir),
    )
    assert result.returncode == 0, result.stderr
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["n_fallback"] == 10  # conf=0.9 的 6 行不回退；conf=0.8 的 10 行回退

    # 测试侧独立复算：只改 conf<0.9 的行
    from hotel_sentiment.metrics import compute_metrics

    mask = np.maximum(laya_p, 1 - laya_p) < 0.9
    oof_sub = platt_oof_probs(base_p[mask], labels[mask], n_splits=5, seed=42)
    fused_cal = laya_p.copy()
    fused_cal[mask] = oof_sub  # 仅校准回退行
    ref = compute_metrics(labels, fused_cal)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["oof_calibrated"]["ece"] == pytest.approx(ref["ece"], abs=1e-12)


def test_fit_platt_fallback_rejects_test_paths_and_bad_inputs(tmp_path):
    laya_csv, base_csv, *_ = write_inputs(tmp_path)
    # 任一输入文件名含 test → 拒绝
    for target, kwargs in (
        ("laya", {"laya_name": "test_predictions.csv"}),
        ("baseline", {"base_name": "test_baseline.csv"}),
    ):
        a, b, *_ = write_inputs(tmp_path / f"bad_{target}", **kwargs)
        result = run_script(
            "--laya-predictions",
            str(a),
            "--baseline-predictions",
            str(b),
            "--out-dir",
            str(tmp_path / "o1"),
        )
        assert result.returncode == 2, result.stderr
        assert "test" in result.stderr
        assert not (tmp_path / "o1").exists()
    # out-dir 含 test → 拒绝
    result = run_script(
        "--laya-predictions",
        str(laya_csv),
        "--baseline-predictions",
        str(base_csv),
        "--out-dir",
        str(tmp_path / "test_out"),
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "test_out").exists()
    # 文件不存在 / 缺列 / id 不对齐 / label 不一致 / 非法阈值
    result = run_script(
        "--laya-predictions",
        str(tmp_path / "nope.csv"),
        "--baseline-predictions",
        str(base_csv),
        "--out-dir",
        str(tmp_path / "o2"),
    )
    assert result.returncode == 2
    bad_cols = tmp_path / "bad_cols.csv"
    pd.DataFrame({"id": ["a"], "prob_positive": [0.5]}).to_csv(bad_cols, index=False)
    result = run_script(
        "--laya-predictions",
        str(bad_cols),
        "--baseline-predictions",
        str(base_csv),
        "--out-dir",
        str(tmp_path / "o3"),
    )
    assert result.returncode == 2
    assert "缺少列" in result.stderr
    # id 不对齐（baseline 少一行）
    base_less = pd.read_csv(base_csv).iloc[:-1]
    less_path = tmp_path / "baseline_less.csv"
    base_less.to_csv(less_path, index=False)
    result = run_script(
        "--laya-predictions",
        str(laya_csv),
        "--baseline-predictions",
        str(less_path),
        "--out-dir",
        str(tmp_path / "o4"),
    )
    assert result.returncode == 2
    assert "id 对齐失败" in result.stderr
    # label 不一致
    base_flipped = pd.read_csv(base_csv)
    base_flipped["label"] = 1 - base_flipped["label"]
    flip_path = tmp_path / "baseline_flipped.csv"
    base_flipped.to_csv(flip_path, index=False)
    result = run_script(
        "--laya-predictions",
        str(laya_csv),
        "--baseline-predictions",
        str(flip_path),
        "--out-dir",
        str(tmp_path / "o5"),
    )
    assert result.returncode == 2
    assert "label 不一致" in result.stderr
    # 非法阈值
    result = run_script(
        "--laya-predictions",
        str(laya_csv),
        "--baseline-predictions",
        str(base_csv),
        "--confidence-threshold",
        "1.5",
        "--out-dir",
        str(tmp_path / "o6"),
    )
    assert result.returncode == 2
    assert not (tmp_path / "o6").exists()


def test_fit_platt_fallback_rejects_no_fallback_rows(tmp_path):
    """全部 Laya 置信度 >= 阈值（无回退行）→ 明确拒绝。"""
    n = 8
    labels = [1] * 4 + [0] * 4
    ids = [f"v-{i:03d}" for i in range(n)]
    laya_path = tmp_path / "validation_predictions.csv"
    base_path = tmp_path / "baseline_validation.csv"
    pd.DataFrame(
        {"id": ids, "label": labels, "prob_positive": [0.95] * 4 + [0.05] * 4}
    ).to_csv(laya_path, index=False)
    pd.DataFrame(
        {"id": ids, "label": labels, "prob_positive": [0.8] * 4 + [0.2] * 4}
    ).to_csv(base_path, index=False)
    result = run_script(
        "--laya-predictions",
        str(laya_path),
        "--baseline-predictions",
        str(base_path),
        "--out-dir",
        str(tmp_path / "o"),
    )
    assert result.returncode == 2
    assert "没有回退行" in result.stderr
    assert not (tmp_path / "o").exists()
