"""shuffle_options 选项轮换训练的纯逻辑测试（不加载模型）。"""

from __future__ import annotations

from typing import Any

import pytest

from hotel_sentiment.prompting import (
    LABEL_TO_ANSWER,
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    option_keys,
    target_for_label,
)
from hotel_sentiment.train import TrainConfig, rotation_order


def test_default_config_unchanged():
    """默认 shuffle_options=False：不启用轮换，既有训练行为逐位不变。"""
    cfg = TrainConfig()
    assert cfg.shuffle_options is False
    cfg.validate()


def test_validate_rejects_non_bool():
    bad: Any = 1
    with pytest.raises(TypeError, match="shuffle_options"):
        TrainConfig(shuffle_options=bad).validate()


def test_rotation_order_deterministic_and_reproducible():
    order1, flags1 = rotation_order(1000, seed=13, epoch=0)
    order2, flags2 = rotation_order(1000, seed=13, epoch=0)
    assert order1 == order2 and flags1 == flags2
    # 同一 epoch 复现；不同 epoch 派生不同 RNG（几乎必然不同）
    o3, f3 = rotation_order(1000, seed=13, epoch=1)
    assert (order1, flags1) != (o3, f3)
    # order 是 0..n-1 的一个排列
    assert sorted(order1) == list(range(1000))
    # 变体大致均衡（固定 seed 下验证，防实现回归）
    n_rev = sum(flags1)
    assert 350 <= n_rev <= 650, f"变体比例失衡: {n_rev}/1000"


def test_rotation_order_edges():
    assert rotation_order(0, seed=13, epoch=0) == ([], [])
    order, flags = rotation_order(5, seed=7, epoch=3)
    assert len(order) == 5 and len(flags) == 5


def test_two_variant_target_mappings():
    """两种 target 映射：current=positive 在槽0，reversed=positive 在槽1。"""
    assert option_keys(QUESTION_CURRENT) == ["positive", "negative"]
    assert option_keys(QUESTION_CURRENT_REVERSED) == ["negative", "positive"]
    assert target_for_label(QUESTION_CURRENT, 1) == [1.0, 0.0]
    assert target_for_label(QUESTION_CURRENT, 0) == [0.0, 1.0]
    assert target_for_label(QUESTION_CURRENT_REVERSED, 1) == [0.0, 1.0]
    assert target_for_label(QUESTION_CURRENT_REVERSED, 0) == [1.0, 0.0]


def test_label_semantics_invariant_under_rotation():
    """标签不因换序改变：两种问题下 one-hot 命中的 key 都等于该标签的答案 key。"""
    for label in (0, 1):
        for question in (QUESTION_CURRENT, QUESTION_CURRENT_REVERSED):
            target = target_for_label(question, label)
            hit_key = option_keys(question)[target.index(1.0)]
            assert hit_key == LABEL_TO_ANSWER[label], (label, hit_key)


def test_train_laya_cli_exposes_flag(capsys):
    """train_laya.py --help 暴露 --shuffle-options 且默认 False。"""
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "train_laya_module",
        Path(__file__).resolve().parents[1] / "scripts" / "train_laya.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv_backup = sys.argv
    sys.argv = ["train_laya.py", "--help"]
    try:
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code == 0
    finally:
        sys.argv = argv_backup
    assert "--shuffle-options" in capsys.readouterr().out
    assert TrainConfig().shuffle_options is False  # 默认不启用
