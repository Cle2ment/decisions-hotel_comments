"""shuffle_options 选项轮换训练的纯逻辑测试（不加载大模型权重）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hotel_sentiment.prompting import (
    LABEL_TO_ANSWER,
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    option_keys,
    target_for_label,
)
from hotel_sentiment.train import TrainConfig, rotation_order

ROOT = Path(__file__).resolve().parents[2]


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


# ---------------------------------------------------------------- 双顺序校准

J_CSV = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "runs"
    / "deep_optimization"
    / "rotation"
    / "prompt_order_J"
    / "validation_prompt_order_predictions.csv"
)
J_T0 = 1.1399828627906363
J_T_TARGET = 1.071358855
J_F1_TARGET = 0.898657
J_ECE_TARGET = 0.02080965


def raw_prob_from_saved(prob: np.ndarray, t0: float) -> np.ndarray:
    """把推理时按 T0 缩放保存的概率还原为 T=1.0 原始概率（z=logit(p)*T0）。"""
    z = (
        np.log(
            np.asarray(prob, dtype=np.float64)
            / (1 - np.asarray(prob, dtype=np.float64))
        )
        * t0
    )
    return 1.0 / (1.0 + np.exp(-z))


@pytest.mark.skipif(
    not J_CSV.is_file(), reason="artifacts 中的 J validation 文件不存在"
)
def test_calibrate_dual_order_reproduces_j_values():
    """calibrate_dual_order（source_temperature=1.0 口径）复现独立分析值。"""
    import pandas as pd

    from hotel_sentiment.train import calibrate_dual_order

    df = pd.read_csv(J_CSV, keep_default_na=False)
    pp_cur = raw_prob_from_saved(df["prob_positive_current"].to_numpy(), J_T0)
    pp_rev = raw_prob_from_saved(df["prob_positive_current_reversed"].to_numpy(), J_T0)
    y = df["label"].to_numpy()
    dual = calibrate_dual_order(pp_cur, pp_rev, y)
    assert dual["temperature"] == pytest.approx(J_T_TARGET, rel=1e-4)
    assert dual["calibrated_val_macro_f1"] == pytest.approx(J_F1_TARGET, abs=1e-4)
    assert dual["val_ece_15bins"] == pytest.approx(J_ECE_TARGET, abs=5e-3)
    assert 0.0 <= dual["single_order_val_macro_f1"] <= 1.0


def test_calibrate_dual_order_degenerate_constant_probs():
    """常量 0.5 输入：目标平坦，T 落在界内且不崩溃，预测恒为 1。"""
    from hotel_sentiment.train import calibrate_dual_order

    pp = np.full(10, 0.5)
    dual = calibrate_dual_order(pp, pp, np.array([1, 0] * 5))
    assert 0.05 <= dual["temperature"] <= 50.0
    assert dual["calibrated_val_macro_f1"] == pytest.approx(1 / 3)  # 全预测 1（macro）


def test_train_head_branches_produce_expected_config(tmp_path):
    """train_head 两条分支：默认不变；True 写入双顺序推理字段（tiny 模型，CPU）。"""
    import json as json_mod
    from types import SimpleNamespace

    import pandas as pd
    import torch
    from laya.agent import _load_tokenizer
    from laya.common import DecisionModel
    from transformers import ModernBertConfig, ModernBertModel

    from hotel_sentiment.modeling import snapshot_dir
    from hotel_sentiment.train import load_split_csv, train_head

    snap = snapshot_dir(ROOT / "artifacts" / "hf_cache")
    if not snap.is_dir():
        pytest.skip("artifacts/hf_cache 快照不存在")
    cfg = json_mod.loads((snap / "rl_agent_config.json").read_text(encoding="utf-8"))
    tok = _load_tokenizer(str(snap / "tokenizer"), cfg)
    enc_cfg = ModernBertConfig(
        vocab_size=tok.vocab_size,  # 真实 tokenizer 的词表，避免 embedding 越界
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=3,
        sep_token_id=4,
    )
    model = DecisionModel(ModernBertModel(enc_cfg), head_layers=1)
    agent = SimpleNamespace(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        cfg={"max_len": 512, "head_max_len": 192},
        model_id="tiny/test",
        revision="0" * 40,
    )
    pos = "房间干净服务好，早餐丰富，下次还来。"
    neg = "房间脏隔音差，服务态度冷淡，不推荐。"
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(
        {"id": range(16), "review": [pos, neg] * 8, "label": [1, 0] * 8}
    ).to_csv(train_csv, index=False)
    val_csv = tmp_path / "validation.csv"
    pd.DataFrame(
        {"id": range(8), "review": [pos, neg] * 4, "label": [1, 0] * 4}
    ).to_csv(val_csv, index=False)
    rows = load_split_csv(train_csv)
    val_rows = load_split_csv(val_csv)

    for shuffle, name in ((False, "default"), (True, "dual")):
        out_dir = tmp_path / name
        config = TrainConfig(epochs=1, shuffle_options=shuffle, log_every=0)
        summary = train_head(agent, rows, val_rows, config, out_dir)
        rc = json_mod.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert rc["inference_option_order"] == (
            "average_current_reversed" if shuffle else "current"
        )
        assert rc["decision_threshold"] == 0.5
        if shuffle:
            assert "dual_order_calibration" in rc
            assert summary["single_order_val_macro_f1"] is not None
        else:
            assert "dual_order_calibration" not in rc
            assert summary["single_order_val_macro_f1"] is None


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
