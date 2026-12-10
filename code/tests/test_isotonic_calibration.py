"""isotonic 概率校准测试：拟合/应用/保存加载/OOF 与 fit 脚本（小数据，CPU）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_sentiment.calibration import (
    apply_isotonic,
    fit_isotonic,
    fit_isotonic_bagged,
    isotonic_oof_probs,
    load_isotonic,
    save_isotonic,
)

CODE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = CODE_ROOT / "scripts" / "fit_isotonic_calibrator.py"


def sample_data(n_per_class=10):
    """确定性小数据：正类概率整体偏高但过度自信程度不同。"""
    rng = np.arange(n_per_class, dtype=np.float64)
    pos = 0.6 + 0.35 * rng / max(n_per_class - 1, 1)  # 0.6..0.95
    neg = 0.05 + 0.35 * rng / max(n_per_class - 1, 1)  # 0.05..0.40
    probs = np.concatenate([pos, neg])
    labels = np.array([1] * n_per_class + [0] * n_per_class)
    return probs, labels


# ---------------------------------------------------------------- fit/apply


def test_fit_and_apply_isotonic_monotone_and_bounded():
    probs, labels = sample_data()
    model = fit_isotonic(probs, labels)
    grid = np.linspace(0.0, 1.0, 21)
    out = apply_isotonic(model, grid)
    assert out.shape == (21,)
    assert np.all(np.diff(out) >= -1e-12)  # 单调不减
    assert np.all((0.0 <= out) & (out <= 1.0))
    # 训练范围内：低概率端映射低于高概率端
    assert apply_isotonic(model, [0.1])[0] < apply_isotonic(model, [0.9])[0]


def test_apply_isotonic_clips_out_of_bounds():
    """out_of_bounds='clip'：超出训练范围的概率截断到端点拟合值。"""
    model = fit_isotonic([0.3, 0.4, 0.6, 0.7], [0, 0, 1, 1])
    lo = apply_isotonic(model, [0.0])[0]
    hi = apply_isotonic(model, [1.0])[0]
    assert lo == pytest.approx(apply_isotonic(model, [0.3])[0], abs=1e-12)
    assert hi == pytest.approx(apply_isotonic(model, [0.7])[0], abs=1e-12)
    assert 0.0 <= lo <= hi <= 1.0


@pytest.mark.parametrize(
    "probs, labels, match",
    [
        ([], [], "形状不匹配或为空"),
        ([0.5, 0.6], [1], "形状不匹配或为空"),
        ([1.5], [1], r"\[0, 1\]"),
        ([-0.1], [0], r"\[0, 1\]"),
        ([float("nan")], [1], r"\[0, 1\]"),
        ([0.5], [2], "0/1"),
    ],
)
def test_fit_isotonic_rejects_invalid(probs, labels, match):
    with pytest.raises(ValueError, match=match):
        fit_isotonic(probs, labels)


def test_apply_isotonic_rejects_invalid():
    model = fit_isotonic([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError, match="为空"):
        apply_isotonic(model, [])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_isotonic(model, [1.2])


def test_save_and_load_isotonic_roundtrip(tmp_path):
    probs, labels = sample_data()
    model = fit_isotonic(probs, labels)
    path = save_isotonic(model, tmp_path / "sub" / "isotonic.joblib")
    loaded = load_isotonic(path)
    grid = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(
        apply_isotonic(loaded, grid), apply_isotonic(model, grid), rtol=1e-12
    )


# ---------------------------------------------------------------- bagging


def test_apply_isotonic_accepts_model_list_and_averages():
    """列表/元组：逐模型 predict 取均值再 clip；单模型行为不变。"""
    m1 = fit_isotonic([0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1])
    m2 = fit_isotonic([0.3, 0.5, 0.7, 0.9], [0, 0, 1, 1])
    grid = np.linspace(0.0, 1.0, 11)
    expected = np.clip(
        (np.asarray(m1.predict(grid)) + np.asarray(m2.predict(grid))) / 2.0, 0.0, 1.0
    )
    np.testing.assert_allclose(apply_isotonic([m1, m2], grid), expected, rtol=1e-12)
    np.testing.assert_allclose(apply_isotonic((m1, m2), grid), expected, rtol=1e-12)
    # 单模型结果不变
    np.testing.assert_allclose(
        apply_isotonic(m1, grid), np.clip(m1.predict(grid), 0.0, 1.0), rtol=1e-12
    )


def test_apply_isotonic_rejects_empty_list_and_bad_types():
    with pytest.raises(ValueError, match="列表为空"):
        apply_isotonic([], [0.5])
    with pytest.raises(TypeError, match="predict"):
        apply_isotonic(123, [0.5])
    with pytest.raises(TypeError, match="predict"):
        apply_isotonic([fit_isotonic([0.2, 0.8], [0, 1]), "not-a-model"], [0.5])


def test_fit_isotonic_bagged_matches_per_fold_models():
    """bagged 模型与 OOF 同一分层折划分：逐个等于按相同折手动拟合的模型。"""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import StratifiedKFold

    probs, labels = sample_data(n_per_class=8)
    models = fit_isotonic_bagged(probs, labels, n_splits=4, seed=42)
    assert len(models) == 4
    assert all(isinstance(m, IsotonicRegression) for m in models)
    # 独立参考：相同 StratifiedKFold 参数手动逐折拟合
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    grid = np.linspace(0.0, 1.0, 11)
    for ref_model, (train_idx, _held) in zip(
        models, skf.split(probs.reshape(-1, 1), labels)
    ):
        ref = fit_isotonic(probs[train_idx], labels[train_idx])
        np.testing.assert_allclose(
            ref_model.predict(grid), ref.predict(grid), rtol=1e-12
        )
    # 列表预测 = 逐模型均值
    manual = np.clip(np.mean([m.predict(grid) for m in models], axis=0), 0.0, 1.0)
    np.testing.assert_allclose(apply_isotonic(models, grid), manual, rtol=1e-12)
    # 同一种子确定性
    again = fit_isotonic_bagged(probs, labels, n_splits=4, seed=42)
    for a, b in zip(models, again):
        np.testing.assert_allclose(a.predict(grid), b.predict(grid), rtol=1e-12)


def test_fit_isotonic_bagged_rejects_insufficient_class_count():
    probs = np.linspace(0.1, 0.9, 7)
    labels = [1, 1, 1, 0, 0, 0, 0]  # 正类只有 3 条 < 5 折
    with pytest.raises(ValueError, match="分层"):
        fit_isotonic_bagged(probs, labels, n_splits=5)


# ---------------------------------------------------------------- OOF


def test_isotonic_oof_probs_shape_range_and_determinism():
    probs, labels = sample_data(n_per_class=8)
    oof1 = isotonic_oof_probs(probs, labels, n_splits=4, seed=42)
    oof2 = isotonic_oof_probs(probs, labels, n_splits=4, seed=42)
    assert oof1.shape == probs.shape
    assert np.all((0.0 <= oof1) & (oof1 <= 1.0))
    assert not np.isnan(oof1).any()
    np.testing.assert_array_equal(oof1, oof2)  # 同一种子确定性


def test_isotonic_oof_probs_reduces_ece_on_miscalibrated_data():
    """两组确定性错校准数据：OOF isotonic 后 ECE 严格下降。"""
    from hotel_sentiment.metrics import expected_calibration_error

    probs = np.array([0.75] * 10 + [0.45] * 10)
    labels = np.array([1] * 10 + [0] * 10)
    oof = isotonic_oof_probs(probs, labels, n_splits=2, seed=0)
    ece_raw = expected_calibration_error(labels, probs)
    ece_oof = expected_calibration_error(labels, oof)
    assert ece_oof < ece_raw


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_splits": True}, "n_splits"),
    ],
)
def test_isotonic_oof_probs_rejects_bad_folds(kwargs, match):
    probs, labels = sample_data()
    with pytest.raises(ValueError, match=match):
        isotonic_oof_probs(probs, labels, **kwargs)


def test_isotonic_oof_probs_rejects_insufficient_class_count():
    probs = np.linspace(0.1, 0.9, 7)
    labels = [1, 1, 1, 0, 0, 0, 0]  # 正类只有 3 条 < 5 折
    with pytest.raises(ValueError, match="分层"):
        isotonic_oof_probs(probs, labels, n_splits=5)


# ---------------------------------------------------------------- fit 脚本


def write_predictions_csv(tmp_path, name="validation_predictions.csv", n_per_class=8):
    probs, labels = sample_data(n_per_class=n_per_class)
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
    assert "FIT ISOTONIC OK" in result.stdout

    model_path = out_dir / "isotonic.joblib"
    assert model_path.exists()
    model = load_isotonic(model_path)
    grid = np.linspace(0.0, 1.0, 11)
    assert np.all(
        (0.0 <= apply_isotonic(model, grid)) & (apply_isotonic(model, grid) <= 1.0)
    )

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for section in ("oof_raw", "oof_calibrated"):
        m = metrics[section]
        for key in (
            "accuracy",
            "macro_f1",
            "negative_recall",
            "positive_recall",
            "ece",
        ):
            assert key in m, (section, key)
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["macro_f1"] <= 1.0
        assert 0.0 <= m["ece"] <= 1.0
    assert metrics["oof_calibrated"]["ece"] <= metrics["oof_raw"]["ece"] + 1e-9

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["method"] == "isotonic"
    assert config["folds"] == 4
    assert config["n_samples"] == 16
    assert config["bagged"] is False  # 默认 full 单模型
    assert config["sklearn_params"] == {
        "out_of_bounds": "clip",
        "y_min": 0.0,
        "y_max": 1.0,
    }


def test_fit_script_bagged_writes_fold_models_and_config(tmp_path):
    pred_csv = write_predictions_csv(tmp_path)
    out_dir = tmp_path / "out_bagged"
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(out_dir),
        "--folds",
        "4",
        "--bagged",
    )
    assert result.returncode == 0, result.stderr
    assert "FIT ISOTONIC OK" in result.stdout

    folds_path = out_dir / "isotonic_folds.joblib"
    assert folds_path.exists()
    assert not (out_dir / "isotonic.joblib").exists()  # bagged 不产单模型文件
    models = load_isotonic(folds_path)
    assert isinstance(models, list) and len(models) == 4
    grid = np.linspace(0.0, 1.0, 11)
    out = apply_isotonic(models, grid)  # 列表直接可用于推理路径
    assert np.all((0.0 <= out) & (out <= 1.0))

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["bagged"] is True
    assert config["folds"] == 4
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["bagged"] is True
    assert metrics["artifacts"]["model"].endswith("isotonic_folds.joblib")
    # OOF 指标仍来自各折留出样本（与单模型模式同一 OOF 口径）
    for section in ("oof_raw", "oof_calibrated"):
        for key in ("accuracy", "macro_f1", "ece"):
            assert key in metrics[section]


def test_fit_script_rejects_test_path(tmp_path):
    pred_csv = write_predictions_csv(tmp_path, name="test_predictions.csv")
    result = run_script(
        "--predictions", str(pred_csv), "--out-dir", str(tmp_path / "o")
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "o").exists()  # 未产生任何产物
    # bagged 模式同样拒绝
    result_bagged = run_script(
        "--predictions", str(pred_csv), "--out-dir", str(tmp_path / "o2"), "--bagged"
    )
    assert result_bagged.returncode == 2
    assert not (tmp_path / "o2").exists()


def test_fit_script_rejects_missing_file_and_columns(tmp_path):
    result = run_script(
        "--predictions", str(tmp_path / "nope.csv"), "--out-dir", str(tmp_path / "o")
    )
    assert result.returncode == 2
    bad = tmp_path / "validation_bad.csv"
    pd.DataFrame({"id": ["a"], "prob_positive": [0.5]}).to_csv(bad, index=False)
    result = run_script("--predictions", str(bad), "--out-dir", str(tmp_path / "o2"))
    assert result.returncode == 2
    assert "缺少列" in result.stderr
