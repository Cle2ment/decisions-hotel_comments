"""feature_head 的线性 probe 训练 / 校准 / 存取测试（合成可分特征，不用真实模型）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hotel_sentiment.calibration import apply_temperature
from hotel_sentiment.feature_head import (
    LinearProbe,
    ProbeConfig,
    load_probe,
    probe_prob_positive,
    save_probe_run,
    train_probe,
)
from hotel_sentiment.metrics import macro_f1, predict_labels


def separable_data(n: int, dim: int = 6, seed: int = 0, noise: float = 0.3):
    """两类沿第 0 维分开的合成特征；标签 1 = 正类。"""
    rng = np.random.default_rng(seed)
    half = n // 2
    pos = rng.normal(1.0, noise, size=(n - half, dim))
    neg = rng.normal(-1.0, noise, size=(half, dim))
    x = np.concatenate([pos, neg]).astype(np.float32)
    y = np.concatenate([np.ones(n - half), np.zeros(half)]).astype(np.int64)
    return x, y


def make_config(**overrides) -> ProbeConfig:
    base = {"epochs": 30, "lr": 0.05, "weight_decay": 0.0, "batch_size": 2, "seed": 13}
    base.update(overrides)
    return ProbeConfig(**base)


def test_probe_output_shape_and_class_order():
    probe = LinearProbe(in_dim=6)
    logits = probe(torch.randn(4, 6))
    assert logits.shape == (4, 2)  # [positive, negative]


def test_train_probe_learns_separable_data():
    x_tr, y_tr = separable_data(200, seed=0)
    x_va, y_va = separable_data(80, seed=1)
    result = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    assert result["best_val_macro_f1"] > 0.95
    assert 1 <= result["best_epoch"] <= 30
    assert result["temperature"] > 0
    assert result["val_metrics"]["macro_f1"] > 0.95
    assert result["feature_dim"] == 6


def test_best_epoch_selected_by_val_macro_f1():
    x_tr, y_tr = separable_data(120, seed=2)
    x_va, y_va = separable_data(60, seed=3)
    result = train_probe(x_tr, y_tr, x_va, y_va, make_config(epochs=8))
    history = result["history"]
    assert len(history) == 8
    best_f1 = max(h["val_macro_f1"] for h in history)
    assert result["best_val_macro_f1"] == best_f1
    first_best = next(h["epoch"] for h in history if h["val_macro_f1"] == best_f1)
    assert result["best_epoch"] == first_best


def test_probability_outputs_valid_and_consistent():
    x_tr, y_tr = separable_data(120, seed=4)
    x_va, y_va = separable_data(60, seed=5)
    result = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    # 温度校准概率与 train_probe 内部口径一致
    probs = apply_temperature(result["val_logits"], result["temperature"])
    assert np.all(probs >= 0) and np.all(probs <= 1)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(result["val_prob_positive"], probs[:, 0])
    # 验证集指标与返回的概率自洽
    preds = predict_labels(result["val_prob_positive"])
    assert macro_f1(y_va, preds) == result["val_metrics"]["macro_f1"]


def test_seed_reproducible():
    x_tr, y_tr = separable_data(100, seed=6)
    x_va, y_va = separable_data(40, seed=7)
    r1 = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    r2 = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    assert r1["best_epoch"] == r2["best_epoch"]
    assert np.allclose(r1["val_logits"], r2["val_logits"])
    assert r1["temperature"] == r2["temperature"]


def test_save_load_roundtrip(tmp_path):
    x_tr, y_tr = separable_data(120, seed=8)
    x_va, y_va = separable_data(60, seed=9)
    result = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    run_config = {"model_id": "fake", "revision": "abc"}
    save_probe_run(tmp_path, result, run_config, make_config())

    model, config, temperature = load_probe(tmp_path)
    assert config["revision"] == "abc"
    assert config["feature_dim"] == 6
    assert temperature == result["temperature"]
    # 加载的模型与原模型概率一致
    p_loaded = probe_prob_positive(model, x_va, temperature)
    p_orig = probe_prob_positive(result["model"], x_va, result["temperature"])
    assert np.allclose(p_loaded, p_orig)
    # 保存的文件齐全
    for name in (
        "probe.pt",
        "config.json",
        "temperature.json",
        "history.json",
        "summary.json",
    ):
        assert (tmp_path / name).exists()


def test_probe_prob_positive_monotonic_with_features():
    x_tr, y_tr = separable_data(200, seed=10)
    x_va, y_va = separable_data(80, seed=11)
    result = train_probe(x_tr, y_tr, x_va, y_va, make_config())
    # 正类均值特征的 prob_positive 应高于负类均值特征
    p = probe_prob_positive(result["model"], x_va, result["temperature"])
    assert p[y_va == 1].mean() > p[y_va == 0].mean()


def test_config_validation():
    with pytest.raises(ValueError, match="epochs"):
        make_config(epochs=0).validate()
    with pytest.raises(ValueError, match="batch_size"):
        make_config(batch_size=0).validate()
    with pytest.raises(ValueError, match="batch_size 只允许 1 或 2"):
        make_config(batch_size=3).validate()
    with pytest.raises(ValueError, match="lr"):
        make_config(lr=0).validate()


def test_train_probe_rejects_bad_inputs():
    x, y = separable_data(40)
    with pytest.raises(ValueError, match="0/1"):
        train_probe(x, np.full(len(y), 2), x, y, make_config())
    with pytest.raises(ValueError, match="维度不一致"):
        train_probe(x, y, x[:, :3], y, make_config())
