"""TrainConfig 约束与 Pass2 候选矩阵配置的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hotel_sentiment.train import TrainConfig

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "laya_candidates.json"

#: 课程固定约束
FIXED = {"max_len": 512, "micro_batch": 1, "grad_accum": 32, "seed": 13, "amp": False}


def test_defaults_respect_fixed_constraints():
    cfg = TrainConfig()
    assert cfg.max_len == 512
    assert cfg.micro_batch == 1
    assert cfg.amp is False
    cfg.validate()


def test_validate_rejects_deviation():
    with pytest.raises(ValueError, match="max_len"):
        TrainConfig(max_len=256).validate()
    with pytest.raises(ValueError, match="micro_batch"):
        TrainConfig(micro_batch=3).validate()
    with pytest.raises(ValueError, match="micro_batch"):
        TrainConfig(micro_batch=0).validate()
    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(epochs=0).validate()
    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(grad_accum=0).validate()


def test_exposed_hyperparameters_accepted():
    cfg = TrainConfig(
        epochs=4, micro_batch=1, grad_accum=32, head_lr=5e-5, weight_decay=0.0, seed=13
    )
    cfg.validate()
    assert cfg.head_lr == 5e-5 and cfg.weight_decay == 0.0


def test_candidate_matrix_matches_spec():
    """候选矩阵必须与 Pass2 规定的 A/B/C/D 完全一致且不违反固定约束。"""
    matrix = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base = matrix["base"]
    for key, want in FIXED.items():
        assert base.get(key) == want, f"base.{key}={base.get(key)!r}，要求 {want!r}"
    got = {
        c["name"]: (c["head_lr"], c["weight_decay"], base["epochs"])
        for c in matrix["candidates"]
    }
    assert got == {
        "A_lr5e-5_wd0.01": (5e-5, 0.01, 4),
        "B_lr2e-4_wd0.01": (2e-4, 0.01, 4),
        "C_lr5e-4_wd0.01": (5e-4, 0.01, 4),
        "D_lr2e-4_wd0.0": (2e-4, 0.0, 4),
    }
    # 每个候选合并 base 后都能通过 TrainConfig 校验
    for c in matrix["candidates"]:
        merged = {**base, **{k: v for k, v in c.items() if k != "name"}}
        TrainConfig(**merged).validate()
