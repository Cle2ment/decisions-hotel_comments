"""lr_schedule / early_stop 逻辑与收敛候选配置的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from hotel_sentiment.train import TrainConfig, build_scheduler, should_early_stop

CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "convergence_candidates.json"
)


def make_optimizer(lr=5e-4):
    p = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.AdamW([p], lr=lr)


def test_defaults_keep_original_behavior():
    cfg = TrainConfig()
    assert cfg.lr_schedule == "cosine"
    assert cfg.early_stop_patience == 0  # 不早停
    assert cfg.early_stop_min_epochs == 10
    cfg.validate()


def test_validate_rejects_bad_schedule_and_patience():
    with pytest.raises(ValueError, match="lr_schedule"):
        TrainConfig(lr_schedule="linear").validate()
    with pytest.raises(ValueError, match="early_stop"):
        TrainConfig(early_stop_patience=-1).validate()
    with pytest.raises(ValueError, match="early_stop"):
        TrainConfig(early_stop_min_epochs=0).validate()


def test_cosine_schedule_matches_original_formula():
    """cosine 路径与 pass1/pass2 使用的 CosineAnnealingLR(T_max, eta_min=1e-6) 一致。"""
    opt = make_optimizer()
    cfg = TrainConfig(lr_schedule="cosine", epochs=4, head_lr=5e-4)
    sched = build_scheduler(opt, cfg, total_updates=100)
    assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(5e-4)
    assert lrs[-1] < lrs[0]  # 单调衰减
    assert min(lrs) >= 1e-6 - 1e-12


def test_constant_schedule_keeps_lr():
    opt = make_optimizer(lr=2e-4)
    cfg = TrainConfig(lr_schedule="constant")
    sched = build_scheduler(opt, cfg, total_updates=100)
    for _ in range(50):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-4)


def test_should_early_stop_rules():
    # patience=0：永不早停（默认行为不变）
    assert not should_early_stop(20, 15, patience=0, min_epochs=10)
    # 未到 min_epochs：即使 patience 耗尽也不停（防止上升期被截断）
    assert not should_early_stop(6, 5, patience=4, min_epochs=10)
    assert not should_early_stop(9, 8, patience=4, min_epochs=10)
    # 达到 min_epochs 且 patience 耗尽：停
    assert should_early_stop(10, 4, patience=4, min_epochs=10)
    assert should_early_stop(14, 9, patience=4, min_epochs=10)
    # patience 未耗尽：继续
    assert not should_early_stop(12, 3, patience=4, min_epochs=10)


def test_convergence_config_matches_spec():
    matrix = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base = matrix["base"]
    for key, want in {
        "epochs": 20,
        "micro_batch": 1,
        "grad_accum": 32,
        "seed": 13,
        "max_len": 512,
        "amp": False,
        "weight_decay": 0.01,
        "negative_loss_weight": 1.0,
        "early_stop_patience": 4,
        "early_stop_min_epochs": 10,
    }.items():
        assert base.get(key) == want, f"base.{key}={base.get(key)!r}，要求 {want!r}"
    got = {c["name"]: (c["head_lr"], c["lr_schedule"]) for c in matrix["candidates"]}
    assert got == {"H_cosine20": (5e-4, "cosine"), "I_constant20": (2e-4, "constant")}
    for c in matrix["candidates"]:
        merged = {**base, **{k: v for k, v in c.items() if k != "name"}}
        TrainConfig(**merged).validate()
