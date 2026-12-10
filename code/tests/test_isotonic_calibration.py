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
    HistogramCalibrator,
    apply_isotonic,
    fit_isotonic,
    fit_isotonic_bagged,
    fit_isotonic_repeated,
    histogram_oof_probs,
    isotonic_oof_probs,
    isotonic_oof_probs_repeated,
    load_isotonic,
    repeat_seed,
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


# ---------------------------------------------------------------- 重复分层交叉


def test_repeat_seed_derivation():
    """派生种子 = base_seed + repeat_index * 1009；repeat 0 即 base seed。"""
    assert repeat_seed(42, 0) == 42
    assert repeat_seed(42, 1) == 42 + 1009
    assert repeat_seed(42, 4) == 42 + 4 * 1009
    assert repeat_seed(7, 3) == 7 + 3 * 1009
    with pytest.raises(ValueError, match="repeat_index"):
        repeat_seed(42, -1)
    with pytest.raises(TypeError, match="repeat_index"):
        repeat_seed(42, True)
    with pytest.raises(TypeError, match="repeat_index"):
        repeat_seed(42, 1.5)  # ty: ignore[invalid-argument-type]


def test_fit_isotonic_repeated_matches_per_repeat_bagged():
    """重复拟合 = 各派生种子 bagged 模型的扁平合并；repeats=1 与 bagged 一致。"""
    probs, labels = sample_data(n_per_class=8)
    models = fit_isotonic_repeated(probs, labels, n_splits=4, seed=42, repeats=3)
    assert len(models) == 12
    expected = []
    for r in range(3):
        expected.extend(
            fit_isotonic_bagged(probs, labels, n_splits=4, seed=repeat_seed(42, r))
        )
    grid = np.linspace(0.0, 1.0, 11)
    for m, ref in zip(models, expected):
        np.testing.assert_allclose(m.predict(grid), ref.predict(grid), rtol=1e-12)
    # 列表预测 = 全部 repeats*folds 个模型的均值
    manual = np.clip(np.mean([m.predict(grid) for m in expected], axis=0), 0.0, 1.0)
    np.testing.assert_allclose(apply_isotonic(models, grid), manual, rtol=1e-12)
    # repeats=1 与单次 bagged 完全一致（默认行为不变）
    single = fit_isotonic_repeated(probs, labels, n_splits=4, seed=42, repeats=1)
    ref = fit_isotonic_bagged(probs, labels, n_splits=4, seed=42)
    assert len(single) == len(ref)
    for a, b in zip(single, ref):
        np.testing.assert_allclose(a.predict(grid), b.predict(grid), rtol=1e-12)


def test_fit_isotonic_repeated_rejects_bad_repeats():
    probs, labels = sample_data(n_per_class=8)
    for bad in (0, -2):
        with pytest.raises(ValueError, match="repeats"):
            fit_isotonic_repeated(probs, labels, n_splits=4, repeats=bad)
    for bad in (True, 1.5):
        with pytest.raises(TypeError, match="repeats"):
            fit_isotonic_repeated(
                probs,
                labels,
                n_splits=4,
                repeats=bad,  # ty: ignore[invalid-argument-type]
            )


def test_isotonic_oof_probs_repeated_per_repeat_matches_single():
    """每个 repeat 的 OOF 与对应派生种子的单次 OOF 完全一致。"""
    probs, labels = sample_data(n_per_class=8)
    oofs = isotonic_oof_probs_repeated(probs, labels, n_splits=4, seed=42, repeats=3)
    assert len(oofs) == 3
    for r, oof in enumerate(oofs):
        ref = isotonic_oof_probs(probs, labels, n_splits=4, seed=repeat_seed(42, r))
        np.testing.assert_array_equal(oof, ref)
        assert np.all((0.0 <= oof) & (oof <= 1.0))
        assert not np.isnan(oof).any()
    # repeats=1 与单次 OOF 一致（默认行为不变）
    single = isotonic_oof_probs_repeated(probs, labels, n_splits=4, seed=42, repeats=1)
    assert len(single) == 1
    np.testing.assert_array_equal(
        single[0], isotonic_oof_probs(probs, labels, n_splits=4, seed=42)
    )
    # 不同派生种子给出不同折划分
    assert not np.array_equal(oofs[0], oofs[1])


# ---------------------------------------------------------------- histogram 分箱校准


def test_histogram_fit_predict_matches_manual_rates():
    """每箱校准率 = (正类数 + alpha*全局率)/(样本数 + alpha)；空箱用全局率。"""
    probs = np.array([0.05, 0.10, 0.20, 0.55, 0.60, 0.95])
    labels = np.array([0, 0, 1, 1, 0, 1])
    alpha = 1.0
    model = HistogramCalibrator(n_bins=10, alpha=alpha).fit(probs, labels)
    global_rate = labels.mean()
    # bin0: [0.0,0.1) → 0.05,0.10? 0.10*10=1.0 → bin1；bin0 只有 0.05
    # bin1: 0.10；bin2: 0.20；bin5: 0.55,0.60? 0.60*10=6.0 → bin6；bin9: 0.95
    assert model.global_rate_ == pytest.approx(global_rate, abs=1e-12)
    rates = model.bin_rates_
    assert rates is not None and rates.shape == (10,)
    # bin0: 1 样本 0 正类
    assert rates[0] == pytest.approx((0 + alpha * global_rate) / (1 + alpha))
    # bin1: 1 样本 0 正类
    assert rates[1] == pytest.approx((0 + alpha * global_rate) / (1 + alpha))
    # bin2: 1 样本 1 正类
    assert rates[2] == pytest.approx((1 + alpha * global_rate) / (1 + alpha))
    # bin5: 1 样本 1 正类
    assert rates[5] == pytest.approx((1 + alpha * global_rate) / (1 + alpha))
    # bin6: 1 样本 0 正类
    assert rates[6] == pytest.approx((0 + alpha * global_rate) / (1 + alpha))
    # bin9: 1 样本 1 正类
    assert rates[9] == pytest.approx((1 + alpha * global_rate) / (1 + alpha))
    # 空箱（bin3/4/7/8）= 全局率
    for b in (3, 4, 7, 8):
        assert rates[b] == pytest.approx(global_rate, abs=1e-12)
    # predict 按所在 bin 返回校准率
    out = model.predict([0.02, 0.25, 0.99])
    np.testing.assert_allclose(out, [rates[0], rates[2], rates[9]], rtol=1e-12)


def test_histogram_bin_boundary_and_p1_in_last_bin():
    """bin 索引与 metrics ECE 同公式；p=0 落首箱，p=1 落最后一箱。"""
    probs = np.array([0.0, 0.5, 1.0])
    labels = np.array([0, 1, 1])
    model = HistogramCalibrator(n_bins=15, alpha=0.0).fit(probs, labels)
    rates = model.bin_rates_
    assert rates is not None
    out = model.predict([0.0, 1.0])
    assert out[0] == pytest.approx(rates[0], abs=1e-12)
    assert out[1] == pytest.approx(rates[14], abs=1e-12)  # p=1 落最后一箱
    # alpha=0：非空箱即经验正类率
    assert rates[0] == pytest.approx(0.0, abs=1e-12)
    assert rates[7] == pytest.approx(1.0, abs=1e-12)  # 0.5*15=7.5 → bin7
    assert rates[14] == pytest.approx(1.0, abs=1e-12)
    # 与 metrics 的 bin 公式一致
    grid = np.linspace(0.0, 1.0, 31)
    expected_idx = np.minimum((grid * 15).astype(int), 14)
    np.testing.assert_array_equal(model._bin_index(grid), expected_idx)


def test_histogram_alpha_smoothing_pulls_toward_global_rate():
    """alpha 越大，箱率越靠近全局正类率；alpha=0 为经验率。"""
    probs = np.array([0.1] * 4 + [0.9] * 4)
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 1])  # 全局 0.5；bin1: 3/4，bin9: 1/4
    m0 = HistogramCalibrator(n_bins=10, alpha=0.0).fit(probs, labels)
    m1 = HistogramCalibrator(n_bins=10, alpha=1.0).fit(probs, labels)
    m5 = HistogramCalibrator(n_bins=10, alpha=5.0).fit(probs, labels)
    r0, r1, r5 = m0.bin_rates_, m1.bin_rates_, m5.bin_rates_
    assert r0 is not None and r1 is not None and r5 is not None
    assert r0[1] == pytest.approx(0.75, abs=1e-12)
    assert r1[1] == pytest.approx((3 + 0.5) / 5, abs=1e-12)
    assert r5[1] == pytest.approx((3 + 2.5) / 9, abs=1e-12)
    # 单调靠近全局率 0.5
    assert 0.5 < r5[1] < r1[1] < r0[1]


def test_histogram_output_clipped_and_apply_isotonic_compatible():
    """输出 clip 到 [0,1]；apply_isotonic 直接兼容单模型与混合列表。"""
    probs, labels = sample_data(n_per_class=8)
    hist = HistogramCalibrator(n_bins=5, alpha=1.0).fit(probs, labels)
    grid = np.linspace(0.0, 1.0, 21)
    out = apply_isotonic(hist, grid)
    np.testing.assert_allclose(out, np.clip(hist.predict(grid), 0.0, 1.0), rtol=1e-12)
    assert np.all((0.0 <= out) & (out <= 1.0))
    # 与 isotonic 混合成列表：逐模型均值
    iso = fit_isotonic(probs, labels)
    mixed = apply_isotonic([iso, hist], grid)
    expected = np.clip(
        (np.asarray(iso.predict(grid)) + hist.predict(grid)) / 2.0, 0.0, 1.0
    )
    np.testing.assert_allclose(mixed, expected, rtol=1e-12)


def test_histogram_save_load_roundtrip(tmp_path):
    probs, labels = sample_data(n_per_class=8)
    model = HistogramCalibrator(n_bins=7, alpha=2.0).fit(probs, labels)
    path = save_isotonic(model, tmp_path / "histogram.joblib")
    loaded = load_isotonic(path)
    assert isinstance(loaded, HistogramCalibrator)
    assert loaded.n_bins == 7 and loaded.alpha == pytest.approx(2.0)
    grid = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(loaded.predict(grid), model.predict(grid), rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        ({"n_bins": 0}, ValueError, "n_bins"),
        ({"n_bins": -3}, ValueError, "n_bins"),
        ({"n_bins": True}, TypeError, "n_bins"),
        ({"n_bins": 2.5}, TypeError, "n_bins"),
        ({"alpha": -0.1}, ValueError, "alpha"),
        ({"alpha": float("nan")}, ValueError, "alpha"),
        ({"alpha": float("inf")}, ValueError, "alpha"),
        ({"alpha": True}, TypeError, "alpha"),
        ({"alpha": "1"}, TypeError, "alpha"),
    ],
)
def test_histogram_rejects_bad_params(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        HistogramCalibrator(**kwargs)


def test_histogram_predict_rejects_unfitted_and_invalid():
    with pytest.raises(ValueError, match="尚未 fit"):
        HistogramCalibrator().predict([0.5])
    model = HistogramCalibrator().fit([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError, match="为空"):
        model.predict([])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.predict([1.2])


def test_histogram_oof_probs_shape_determinism_and_ece_reduction():
    """OOF：形状/范围/确定性；错校准数据上 ECE 严格下降。"""
    from hotel_sentiment.metrics import expected_calibration_error

    probs, labels = sample_data(n_per_class=8)
    oof1 = histogram_oof_probs(probs, labels, n_splits=4, seed=42, alpha=1.0)
    oof2 = histogram_oof_probs(probs, labels, n_splits=4, seed=42, alpha=1.0)
    assert oof1.shape == probs.shape
    assert np.all((0.0 <= oof1) & (oof1 <= 1.0))
    assert not np.isnan(oof1).any()
    np.testing.assert_array_equal(oof1, oof2)
    # 与相同 StratifiedKFold 手动逐折拟合的参考实现完全一致
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    ref = np.full(probs.shape, np.nan)
    for train_idx, held_idx in skf.split(probs.reshape(-1, 1), labels):
        m = HistogramCalibrator(n_bins=15, alpha=1.0).fit(
            probs[train_idx], labels[train_idx]
        )
        ref[held_idx] = m.predict(probs[held_idx])
    np.testing.assert_allclose(oof1, ref, rtol=1e-12)
    # 两组确定性错校准数据：OOF 后 ECE 严格下降
    probs2 = np.array([0.75] * 10 + [0.45] * 10)
    labels2 = np.array([1] * 10 + [0] * 10)
    oof = histogram_oof_probs(probs2, labels2, n_splits=2, seed=0, alpha=1.0)
    assert expected_calibration_error(labels2, oof) < expected_calibration_error(
        labels2, probs2
    )


def test_histogram_oof_probs_rejects_bad_folds_and_class_count():
    probs, labels = sample_data()
    with pytest.raises(ValueError, match="n_splits"):
        histogram_oof_probs(probs, labels, n_splits=1)
    probs2 = np.linspace(0.1, 0.9, 7)
    labels2 = [1, 1, 1, 0, 0, 0, 0]  # 正类只有 3 条 < 5 折
    with pytest.raises(ValueError, match="分层"):
        histogram_oof_probs(probs2, labels2, n_splits=5)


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


def test_fit_script_default_repeats_one_unchanged(tmp_path):
    """默认 --repeats 1：产物与指标结构保持原行为（单次 OOF + 单模型）。"""
    pred_csv = write_predictions_csv(tmp_path)
    out_dir = tmp_path / "out_default"
    result = run_script(
        "--predictions", str(pred_csv), "--out-dir", str(out_dir), "--folds", "4"
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "isotonic.joblib").exists()
    assert not (out_dir / "isotonic_folds.joblib").exists()
    assert not (out_dir / "isotonic_repeated.joblib").exists()
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["repeats"] == 1
    assert config["seed"] == 42
    assert config["seeds"] == [42]
    assert config["method"] == "isotonic"
    assert "n_bins" not in config and "alpha" not in config  # 默认无 histogram 键
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "oof_calibrated" in metrics
    assert "oof_calibrated_repeats" not in metrics
    assert "oof_calibrated_summary" not in metrics


def test_fit_script_repeated_writes_merged_models_and_summary(tmp_path):
    """--repeats 3：合并 12 个模型，metrics 记录各 repeat 与均值/std 汇总。"""
    from hotel_sentiment.metrics import compute_metrics

    pred_csv = write_predictions_csv(tmp_path)
    out_dir = tmp_path / "out_repeated"
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(out_dir),
        "--folds",
        "4",
        "--repeats",
        "3",
    )
    assert result.returncode == 0, result.stderr
    assert "FIT ISOTONIC OK" in result.stdout

    rep_path = out_dir / "isotonic_repeated.joblib"
    assert rep_path.exists()
    assert not (out_dir / "isotonic.joblib").exists()  # 重复模式不产单模型文件
    assert not (out_dir / "isotonic_folds.joblib").exists()  # 也不产单次 bagged 文件
    models = load_isotonic(rep_path)
    assert isinstance(models, list) and len(models) == 12
    grid = np.linspace(0.0, 1.0, 11)
    out = apply_isotonic(models, grid)  # 扁平列表直接可用于推理路径
    assert np.all((0.0 <= out) & (out <= 1.0))

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["repeats"] == 3
    assert config["seed"] == 42
    assert config["seeds"] == [42, 42 + 1009, 42 + 2 * 1009]
    assert config["bagged"] is False  # 显式 flag 如实记录（重复模式内部即 bagged）
    assert config["folds"] == 4

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "oof_calibrated" not in metrics  # 重复模式不用单次 OOF 冒充汇总
    repeats = metrics["oof_calibrated_repeats"]
    assert len(repeats) == 3
    assert [m["seed"] for m in repeats] == config["seeds"]
    assert [m["repeat"] for m in repeats] == [0, 1, 2]
    for m in repeats:
        for key in (
            "accuracy",
            "macro_f1",
            "negative_recall",
            "positive_recall",
            "ece",
        ):
            assert key in m, key
        assert 0.0 <= m["ece"] <= 1.0
    summary = metrics["oof_calibrated_summary"]
    for key in ("accuracy", "macro_f1", "negative_recall", "positive_recall", "ece"):
        values = [m[key] for m in repeats]
        assert summary[key]["mean"] == pytest.approx(float(np.mean(values)), abs=1e-12)
        assert summary[key]["std"] == pytest.approx(
            float(np.std(values, ddof=1)), abs=1e-12
        )
    assert metrics["artifacts"]["model"].endswith("isotonic_repeated.joblib")

    # 与库函数逐 repeat 复算一致（同一输入 CSV 的 probs/labels）
    probs, labels = sample_data(n_per_class=8)
    ref_oofs = isotonic_oof_probs_repeated(
        probs, labels, n_splits=4, seed=42, repeats=3
    )
    for m, oof in zip(repeats, ref_oofs):
        ref = compute_metrics(labels, oof)
        assert m["ece"] == pytest.approx(ref["ece"], abs=1e-12)
        assert m["macro_f1"] == pytest.approx(ref["macro_f1"], abs=1e-12)
        assert m["accuracy"] == pytest.approx(ref["accuracy"], abs=1e-12)


def test_fit_script_repeated_rejects_test_path(tmp_path):
    """重复模式同样在 test 文件名上直接拒绝，且不产生任何产物。"""
    pred_csv = write_predictions_csv(tmp_path, name="test_predictions.csv")
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(tmp_path / "o"),
        "--repeats",
        "3",
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "o").exists()


def test_fit_script_rejects_bad_repeats(tmp_path):
    pred_csv = write_predictions_csv(tmp_path)
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(tmp_path / "o"),
        "--repeats",
        "0",
    )
    assert result.returncode == 2
    assert "repeats" in result.stderr
    assert not (tmp_path / "o").exists()


def test_fit_script_histogram_writes_model_metrics_and_config(tmp_path):
    """--method histogram：保存 histogram.joblib，config 记录 method/n_bins/alpha。"""
    from hotel_sentiment.metrics import compute_metrics

    pred_csv = write_predictions_csv(tmp_path)
    out_dir = tmp_path / "out_hist"
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(out_dir),
        "--folds",
        "4",
        "--method",
        "histogram",
        "--n-bins",
        "10",
        "--alpha",
        "0.5",
    )
    assert result.returncode == 0, result.stderr
    assert "FIT ISOTONIC OK" in result.stdout
    assert "[oof-histogram]" in result.stdout

    model_path = out_dir / "histogram.joblib"
    assert model_path.exists()
    assert not (out_dir / "isotonic.joblib").exists()  # histogram 不产 isotonic 文件
    model = load_isotonic(model_path)
    assert isinstance(model, HistogramCalibrator)
    assert model.n_bins == 10 and model.alpha == pytest.approx(0.5)
    grid = np.linspace(0.0, 1.0, 11)
    out = apply_isotonic(model, grid)  # 直接可用于推理路径
    assert np.all((0.0 <= out) & (out <= 1.0))

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["method"] == "histogram"
    assert config["n_bins"] == 10
    assert config["alpha"] == pytest.approx(0.5)
    assert config["folds"] == 4
    assert config["repeats"] == 1
    assert "sklearn_params" not in config  # histogram 无 isotonic 参数

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    for section in ("oof_raw", "oof_calibrated"):
        for key in ("accuracy", "macro_f1", "ece"):
            assert key in metrics[section]
    assert metrics["artifacts"]["model"].endswith("histogram.joblib")
    # OOF 指标与库函数同口径复算一致
    probs, labels = sample_data(n_per_class=8)
    ref_oof = histogram_oof_probs(
        probs, labels, n_splits=4, seed=42, alpha=0.5, n_bins=10
    )
    ref = compute_metrics(labels, ref_oof)
    assert metrics["oof_calibrated"]["ece"] == pytest.approx(ref["ece"], abs=1e-12)
    assert metrics["oof_calibrated"]["macro_f1"] == pytest.approx(
        ref["macro_f1"], abs=1e-12
    )


def test_fit_script_histogram_rejects_test_path_and_bad_args(tmp_path):
    """histogram 模式：test 文件名拒绝；与 --bagged/--repeats>1 及非法参数拒绝。"""
    pred_csv = write_predictions_csv(tmp_path, name="test_predictions.csv")
    result = run_script(
        "--predictions",
        str(pred_csv),
        "--out-dir",
        str(tmp_path / "o"),
        "--method",
        "histogram",
    )
    assert result.returncode == 2
    assert "test" in result.stderr
    assert not (tmp_path / "o").exists()

    ok_csv = write_predictions_csv(tmp_path)
    for extra in (
        ["--bagged"],
        ["--repeats", "2"],
        ["--n-bins", "0"],
        ["--alpha", "-1"],
    ):
        out_dir = tmp_path / ("o_" + "_".join(a.strip("-") for a in extra))
        result = run_script(
            "--predictions",
            str(ok_csv),
            "--out-dir",
            str(out_dir),
            "--method",
            "histogram",
            *extra,
        )
        assert result.returncode == 2, (extra, result.stderr)
        assert not out_dir.exists()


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
