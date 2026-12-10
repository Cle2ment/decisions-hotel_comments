"""保方向置信度校准测试：DirectionPreservingCalibrator 与 fit 脚本（小数据 CPU）。

核心不变量：校准前后按同一阈值判类逐位一致（零翻转），置信度 >= 0.5。
只覆盖库函数与脚本；fusion 集成见 tests/test_fusion.py。不接触 test。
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
    DirectionPreservingCalibrator,
    apply_isotonic,
    direction_oof_probs,
    load_isotonic,
    save_isotonic,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = CODE_ROOT / "scripts" / "fit_direction_calibrator.py"


def sample_data(n_per_class=12, with_errors=False):
    """确定性小数据：正类概率偏高、负类偏低，整体错校准（过度自信）。

    ``with_errors=True`` 时加入被判错的样本，用于验证翻转不变量不受影响。
    """
    rng = np.arange(n_per_class, dtype=np.float64)
    pos = 0.55 + 0.4 * rng / max(n_per_class - 1, 1)  # 0.55..0.95
    neg = 0.05 + 0.4 * rng / max(n_per_class - 1, 1)  # 0.05..0.45
    probs = np.concatenate([pos, neg])
    labels = np.array([1] * n_per_class + [0] * n_per_class)
    if with_errors:
        probs[:2] = 0.3  # 正类被判 0（错）
        probs[n_per_class : n_per_class + 2] = 0.7  # 负类被判 1（错）
    return probs, labels


# ---------------------------------------------------------------- 校准器


def test_fit_calibrate_preserves_labels_and_bounds():
    """校准前后按 0.5 判类逐位相同；校准置信度 >= 0.5，输出在 [0,1]。"""
    probs, labels = sample_data(with_errors=True)
    model = DirectionPreservingCalibrator().fit(probs, labels)
    out = model.calibrate(probs)
    assert out.shape == probs.shape
    assert np.all((0.0 <= out) & (out <= 1.0))
    np.testing.assert_array_equal(out >= 0.5, probs >= 0.5)  # 零翻转
    np.testing.assert_array_equal(out >= 0.5, (probs >= 0.5).astype(bool))
    # 校准置信度 = max(p', 1-p') >= 0.5
    assert np.all(np.maximum(out, 1.0 - out) >= 0.5 - 1e-12)
    # predict 与 calibrate 等价（apply_isotonic 依赖此语义）
    np.testing.assert_array_equal(model.predict(probs), out)


def test_calibrated_confidence_monotone_in_original_confidence():
    """置信度到正确率的 isotonic 映射单调不减：原置信度高则校准置信度不低。"""
    probs, labels = sample_data()
    model = DirectionPreservingCalibrator().fit(probs, labels)
    grid = np.linspace(0.0, 1.0, 41)
    out = model.calibrate(grid)
    cal_conf = np.maximum(out, 1.0 - out)
    # 按原置信度排序后检查单调（网格对称，左右两侧共享同一映射）
    conf = np.maximum(grid, 1.0 - grid)
    order = np.argsort(conf)
    assert np.all(np.diff(cal_conf[order]) >= -1e-12)


def test_threshold_boundary_pred_at_threshold_is_positive():
    """p 恰好等于阈值判为正类；p 略低于阈值判为负类，重建后仍不跨 0.5。"""
    probs = np.array([0.0, 0.49, 0.5, 0.51, 1.0])
    labels = np.array([0, 0, 1, 1, 1])
    model = DirectionPreservingCalibrator().fit(probs, labels)
    out = model.calibrate(probs)
    np.testing.assert_array_equal(out >= 0.5, probs >= 0.5)
    assert out[0] <= 0.5 and out[1] <= 0.5
    assert out[2] >= 0.5 and out[3] >= 0.5 and out[4] >= 0.5


def test_direction_calibration_reduces_ece_on_miscalibrated_data():
    """全部判对但置信度错校准：校准置信度抬到 1，ECE 严格下降、零翻转。"""
    from hotel_sentiment.metrics import expected_calibration_error

    probs = np.array([0.75] * 10 + [0.45] * 10)
    labels = np.array([1] * 10 + [0] * 10)
    model = DirectionPreservingCalibrator().fit(probs, labels)
    out = model.calibrate(probs)
    assert expected_calibration_error(labels, out) < expected_calibration_error(
        labels, probs
    )
    np.testing.assert_array_equal(out >= 0.5, probs >= 0.5)


def test_custom_threshold_fit_and_reconstruction_invariant():
    """自定义阈值：pred = p>=t 用于拟合；重建恒满足 p'>=0.5 ⟺ pred==1。"""
    probs, labels = sample_data(with_errors=True)
    t = 0.3
    model = DirectionPreservingCalibrator().fit(probs, labels, threshold=t)
    out = model.calibrate(probs, threshold=t)
    pred = (probs >= t).astype(int)
    # 结构性不变量以 0.5 为决策边界：两侧与拟合阈值下的类别一致
    assert np.all((out >= 0.5) == (pred == 1))
    assert np.all(out[out < 0.5] < 0.5)  # 负类重建值严格低于 0.5（零翻转）


def test_save_load_roundtrip_and_apply_isotonic_compat(tmp_path):
    probs, labels = sample_data()
    model = DirectionPreservingCalibrator().fit(probs, labels)
    grid = np.linspace(0.0, 1.0, 21)
    np.testing.assert_allclose(
        apply_isotonic(model, grid), model.calibrate(grid), rtol=1e-12
    )
    path = save_isotonic(model, tmp_path / "sub" / "direction_isotonic.joblib")
    loaded = load_isotonic(path)
    assert isinstance(loaded, DirectionPreservingCalibrator)
    np.testing.assert_array_equal(loaded.calibrate(grid), model.calibrate(grid))
    np.testing.assert_array_equal(
        apply_isotonic(loaded, grid), apply_isotonic(model, grid)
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
def test_fit_rejects_invalid_data(probs, labels, match):
    with pytest.raises(ValueError, match=match):
        DirectionPreservingCalibrator().fit(probs, labels)


@pytest.mark.parametrize(
    "threshold, exc, match",
    [
        (0.0, ValueError, "threshold"),
        (1.0, ValueError, "threshold"),
        (-0.1, ValueError, "threshold"),
        (float("nan"), ValueError, "threshold"),
        (True, TypeError, "threshold"),
        ("0.5", TypeError, "threshold"),
    ],
)
def test_rejects_invalid_threshold(threshold, exc, match):
    probs, labels = sample_data(n_per_class=6)
    with pytest.raises(exc, match=match):
        DirectionPreservingCalibrator().fit(probs, labels, threshold=threshold)
    model = DirectionPreservingCalibrator().fit(probs, labels)
    with pytest.raises(exc, match=match):
        model.calibrate(probs, threshold=threshold)


def test_calibrate_rejects_unfitted_and_invalid_input():
    with pytest.raises(ValueError, match="尚未 fit"):
        DirectionPreservingCalibrator().calibrate([0.5])
    model = DirectionPreservingCalibrator().fit([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError, match="为空"):
        model.calibrate([])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.calibrate([1.2])


# ---------------------------------------------------------------- OOF


def test_direction_oof_probs_zero_flips_determinism_and_manual_match():
    """OOF：零翻转、形状/范围、确定性，且与相同 StratifiedKFold 逐折拟合一致。"""
    from sklearn.model_selection import StratifiedKFold

    probs, labels = sample_data(n_per_class=8, with_errors=True)
    oof1 = direction_oof_probs(probs, labels, n_splits=4, seed=42)
    oof2 = direction_oof_probs(probs, labels, n_splits=4, seed=42)
    assert oof1.shape == probs.shape
    assert np.all((0.0 <= oof1) & (oof1 <= 1.0))
    assert not np.isnan(oof1).any()
    np.testing.assert_array_equal(oof1, oof2)
    np.testing.assert_array_equal(oof1 >= 0.5, probs >= 0.5)  # 零翻转
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    ref = np.full(probs.shape, np.nan)
    for train_idx, held_idx in skf.split(probs.reshape(-1, 1), labels):
        m = DirectionPreservingCalibrator().fit(probs[train_idx], labels[train_idx])
        ref[held_idx] = m.calibrate(probs[held_idx])
    np.testing.assert_array_equal(oof1, ref)


def test_direction_oof_probs_rejects_bad_folds_and_class_count():
    probs, labels = sample_data()
    with pytest.raises(ValueError, match="n_splits"):
        direction_oof_probs(probs, labels, n_splits=1)
    probs2 = np.linspace(0.1, 0.9, 7)
    labels2 = [1, 1, 1, 0, 0, 0, 0]  # 正类只有 3 条 < 5 折
    with pytest.raises(ValueError, match="分层"):
        direction_oof_probs(probs2, labels2, n_splits=5)


# ---------------------------------------------------------------- fit 脚本


def write_predictions_csv(tmp_path, name="validation_predictions.csv", n_per_class=10):
    probs, labels = sample_data(n_per_class=n_per_class, with_errors=False)
    df = pd.DataFrame(
        {
            "id": [f"v-{i}" for i in range(len(labels))],
            "label": labels,
            "prob_positive": probs,
        }
    )
    path = tmp_path / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def run_script(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=CODE_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_fit_script_writes_model_metrics_and_config(tmp_path):
    pred_csv = write_predictions_csv(tmp_path)
    out_dir = tmp_path / "out"
    result = run_script(
        "--predictions", str(pred_csv), "--out-dir", str(out_dir), "--folds", "4"
    )
    assert result.returncode == 0, result.stderr
    assert "FIT DIRECTION CALIBRATOR OK" in result.stdout
    assert "label_flips=0" in result.stdout

    model_path = out_dir / "direction_isotonic.joblib"
    assert model_path.exists()
    model = load_isotonic(model_path)
    assert isinstance(model, DirectionPreservingCalibrator)
    grid = np.linspace(0.0, 1.0, 11)
    out = apply_isotonic(model, grid)  # 直接可用于推理路径
    assert np.all((0.0 <= out) & (out <= 1.0))

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["method"] == "direction_isotonic"
    assert config["folds"] == 4
    assert config["threshold"] == 0.5
    assert config["sklearn_params"] == {
        "out_of_bounds": "clip",
        "y_min": 0.5,
        "y_max": 1.0,
    }
    assert config["n_samples"] == 20

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for section in ("oof_raw", "oof_calibrated"):
        for key in (
            "accuracy",
            "macro_f1",
            "negative_recall",
            "positive_recall",
            "ece",
        ):
            assert key in metrics[section], (section, key)
        assert 0.0 <= metrics[section]["ece"] <= 1.0
    assert metrics["label_flips"] == 0
    assert metrics["artifacts"]["model"].endswith("direction_isotonic.joblib")
    assert metrics["oof_calibrated"]["ece"] <= metrics["oof_raw"]["ece"] + 1e-9

    # 与库函数逐折复算一致（同一输入 CSV 的 probs/labels）
    from hotel_sentiment.metrics import compute_metrics

    probs, labels = sample_data(n_per_class=10, with_errors=False)
    ref_oof = direction_oof_probs(probs, labels, n_splits=4, seed=42)
    ref = compute_metrics(labels, ref_oof)
    assert metrics["oof_calibrated"]["ece"] == pytest.approx(ref["ece"], abs=1e-12)
    assert metrics["oof_calibrated"]["macro_f1"] == pytest.approx(
        ref["macro_f1"], abs=1e-12
    )


def test_fit_script_rejects_test_path(tmp_path):
    pred_csv = write_predictions_csv(tmp_path, name="test_predictions.csv")
    result = run_script(
        "--predictions", str(pred_csv), "--out-dir", str(tmp_path / "o")
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "o").exists()
    # 输出路径含 test 同样拒绝
    ok_csv = write_predictions_csv(tmp_path)
    result = run_script(
        "--predictions", str(ok_csv), "--out-dir", str(tmp_path / "test_out")
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "test_out").exists()


def test_fit_script_rejects_missing_file_columns_and_bad_args(tmp_path):
    result = run_script(
        "--predictions", str(tmp_path / "nope.csv"), "--out-dir", str(tmp_path / "o")
    )
    assert result.returncode == 2
    bad = tmp_path / "validation_bad.csv"
    pd.DataFrame({"id": ["a"], "prob_positive": [0.5]}).to_csv(bad, index=False)
    result = run_script("--predictions", str(bad), "--out-dir", str(tmp_path / "o2"))
    assert result.returncode == 2
    assert "缺少列" in result.stderr
    ok_csv = write_predictions_csv(tmp_path)
    for extra in (["--folds", "1"], ["--threshold", "1.0"]):
        result = run_script(
            "--predictions", str(ok_csv), "--out-dir", str(tmp_path / "o3"), *extra
        )
        assert result.returncode == 2, extra
        assert not (tmp_path / "o3").exists()
