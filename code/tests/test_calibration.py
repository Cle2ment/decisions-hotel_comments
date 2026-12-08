"""calibration 的温度缩放与 ECE 测试。"""

from __future__ import annotations

import numpy as np
import pytest

from hotel_sentiment.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    load_temperature,
    save_temperature,
)


def make_overconfident(n=400, seed=0):
    """生成过自信 logits：T=1 的 NLL 高于最优温度。"""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    logits = rng.normal(0, 0.5, (n, 2))
    logits[np.arange(n), labels] += 0.6  # 60% 左右正确的弱信号
    logits *= 8.0  # 放大成过自信
    return logits, labels


def nll(probs, labels):
    return float(-np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean())


def test_fit_temperature_reduces_nll():
    logits, labels = make_overconfident()
    t = fit_temperature(logits, labels)
    assert t > 1.0, f"过自信 logits 应拟合出 T>1，得到 {t}"
    assert nll(apply_temperature(logits, t), labels) < nll(
        apply_temperature(logits, 1.0), labels
    )


def test_apply_temperature_probs_valid():
    logits, _ = make_overconfident(50)
    probs = apply_temperature(logits, 2.0)
    assert probs.shape == (50, 2)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-9)
    assert (probs >= 0).all()


def test_apply_temperature_rejects_nonpositive():
    with pytest.raises(ValueError):
        apply_temperature(np.zeros((2, 2)), 0.0)


def test_ece_near_zero_when_confidence_matches_accuracy():
    rng = np.random.default_rng(1)
    n = 4000
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.uniform(size=n) < conf  # 置信度 = 真实正确率
    probs = np.stack([conf, 1 - conf], axis=1)  # argmax 恒为类别 0
    labels = np.where(correct, 0, 1)
    ece = expected_calibration_error(probs, labels, n_bins=15)
    assert 0.0 <= ece < 0.05


def test_temperature_save_load_roundtrip(tmp_path):
    p = tmp_path / "temperature.json"
    save_temperature(1.732, p)
    assert load_temperature(p) == pytest.approx(1.732)
