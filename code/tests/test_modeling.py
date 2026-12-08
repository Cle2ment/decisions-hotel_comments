"""modeling 的冻结 / 指纹 / 决策头存取测试（用极小随机编码器，不下载权重）。"""

from __future__ import annotations

import pytest
import torch
from laya.common import DecisionModel

from hotel_sentiment.modeling import (
    encoder_fingerprint,
    freeze_encoder,
    head_state_dict,
    load_head_state,
    verify_encoder_frozen,
)


def tiny_model() -> DecisionModel:
    from transformers import ModernBertConfig, ModernBertModel

    cfg = ModernBertConfig(
        vocab_size=128,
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
    return DecisionModel(ModernBertModel(cfg), head_layers=1)


def test_freeze_encoder_blocks_encoder_params():
    model = tiny_model()
    counts = freeze_encoder(model)
    verify_encoder_frozen(model)
    assert counts["frozen_params"] > 0
    assert counts["trainable_params"] > 0
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert any(
        p.requires_grad
        for n, p in model.named_parameters()
        if not n.startswith("encoder.")
    )


def test_verify_encoder_frozen_raises_when_unfrozen():
    model = tiny_model()
    with pytest.raises(RuntimeError, match="未完全冻结"):
        verify_encoder_frozen(model)


def test_fingerprint_stable_and_sensitive():
    model = tiny_model()
    fp1 = encoder_fingerprint(model)
    assert fp1 == encoder_fingerprint(model)
    with torch.no_grad():
        next(model.encoder.parameters()).add_(1.0)
    assert encoder_fingerprint(model) != fp1
    # 只改决策头不影响编码器指纹
    fp2 = encoder_fingerprint(model)
    with torch.no_grad():
        scorer_linear = model.scorer[1]
        assert isinstance(scorer_linear, torch.nn.Linear)
        scorer_linear.weight.add_(1.0)
    assert encoder_fingerprint(model) == fp2


def test_head_state_roundtrip_restores_head_only():
    torch.manual_seed(0)
    model = tiny_model()
    original = head_state_dict(model)
    assert all(not k.startswith("encoder.") for k in original)
    enc_before = {
        k: v.clone() for k, v in model.state_dict().items() if k.startswith("encoder.")
    }
    with torch.no_grad():
        for v in model.parameters():
            v.add_(torch.randn_like(v) * 0.1)
    load_head_state(model, original)
    state = model.state_dict()
    for k, v in original.items():
        assert torch.equal(state[k], v), k
    # 编码器保持被改动后的值：load_head_state 不触碰编码器
    for k, v in enc_before.items():
        assert not torch.equal(state[k], v), k


def test_option_order_matches_label_mapping():
    """回归：选项顺序 [positive, negative] 与标签 1/0 的映射必须一致。"""
    from hotel_sentiment.modeling import ANSWER_TO_LABEL, SENTIMENT_QUESTION

    options = list(SENTIMENT_QUESTION["criteria"].keys())
    assert options == ["positive", "negative"]
    assert ANSWER_TO_LABEL[options[0]] == 1  # argmax=0 -> 标签 1
    assert ANSWER_TO_LABEL[options[1]] == 0  # argmax=1 -> 标签 0
