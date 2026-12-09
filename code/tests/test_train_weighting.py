"""negative_loss_weight 加权正确性测试：手算对照 + 只影响负类项 + 梯度证据。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from laya.train import soft_ce_loss

from hotel_sentiment.train import TrainConfig, weighted_soft_ce_loss


def make_batch():
    """3 个样本：0/2 为负类（target[1]=1），1 为正类（target[0]=1），K=2 个选项。"""
    torch.manual_seed(7)
    logits = torch.tensor([[0.3, -0.7], [1.2, 0.1], [-0.4, 0.9]], requires_grad=True)
    target = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    mask = torch.ones(3, 2, dtype=torch.bool)
    return logits, target, mask


def manual_per_sample(logits, target):
    logp = torch.log_softmax(logits, dim=-1)
    return -(target * logp).sum(-1)


def test_weight_one_matches_native_exactly():
    logits, target, mask = make_batch()
    native = soft_ce_loss(logits, target, mask)
    weighted = weighted_soft_ce_loss(logits, target, mask, 1.0)
    assert torch.equal(native, weighted)  # 默认路径直接调用原生实现


def test_weighted_loss_matches_hand_computation():
    logits, target, mask = make_batch()
    w = 1.5
    got = weighted_soft_ce_loss(logits, target, mask, w)
    per = manual_per_sample(logits.detach(), target)  # [neg, pos, neg]
    weights = torch.tensor([w, 1.0, w])
    want = (per * weights).sum() / len(per)  # 归一化除以 N，不是权重和
    assert got.item() == pytest.approx(want.item(), rel=1e-6)


def test_weight_only_affects_negative_terms():
    """只含正类样本时，任何权重下损失都与原生一致。"""
    logits, target, mask = make_batch()
    pos_only = target[:, 0] == 1  # 第 1 个样本
    logits_pos = logits[pos_only]
    target_pos = target[pos_only]
    mask_pos = mask[pos_only]
    native = soft_ce_loss(logits_pos, target_pos, mask_pos)
    for w in (1.0, 1.25, 1.5, 3.0):
        got = weighted_soft_ce_loss(logits_pos, target_pos, mask_pos, w)
        assert got.item() == pytest.approx(native.item(), rel=1e-6), w


def test_gradient_scales_only_for_negative_samples():
    """∂loss/∂per_i = w_i/N：负类样本梯度恒为原生的 w 倍，正类不变。"""
    w = 2.0
    logits, target, mask = make_batch()
    native = soft_ce_loss(logits, target, mask)
    gn = torch.autograd.grad(native, logits, retain_graph=True)[0]
    weighted = weighted_soft_ce_loss(logits, target, mask, w)
    gw = torch.autograd.grad(weighted, logits)[0]
    scale = torch.tensor([w, 1.0, w])  # 相对原生 mean：负类 w 倍、正类 1 倍
    torch.testing.assert_close(gw, gn * scale[:, None], rtol=1e-5, atol=1e-7)


def test_batch1_weighting_not_canceled():
    """回归：micro_batch=1 时权重不得抵消（除以权重和会让 batch=1 加权失效）。"""
    logits, target, mask = make_batch()
    neg = 0  # 负类样本
    lg, tg, mk = logits[neg : neg + 1], target[neg : neg + 1], mask[neg : neg + 1]
    native = soft_ce_loss(lg, tg, mk)
    gw = torch.autograd.grad(weighted_soft_ce_loss(lg, tg, mk, 2.0), logits)[0][0]
    gn = torch.autograd.grad(native, logits)[0][0]
    torch.testing.assert_close(gw, gn * 2.0, rtol=1e-5, atol=1e-7)


def test_train_config_validates_weight():
    TrainConfig(negative_loss_weight=1.25).validate()
    with pytest.raises(ValueError, match="negative_loss_weight"):
        TrainConfig(negative_loss_weight=0.0).validate()
    with pytest.raises(ValueError, match="negative_loss_weight"):
        TrainConfig(negative_loss_weight=-1.0).validate()
    with pytest.raises(ValueError, match="negative_loss_weight"):
        TrainConfig(negative_loss_weight=float("nan")).validate()
    # 默认 1.0 保持既有行为
    assert TrainConfig().negative_loss_weight == 1.0


def test_numpy_cross_check():
    """与 numpy 独立手算对照（不共享 torch 代码路径）。"""
    logits = np.array([[0.3, -0.7], [1.2, 0.1], [-0.4, 0.9]])
    labels = np.array([1, 0, 1])  # 选项索引：0=positive, 1=negative
    w = 1.25
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    per = -logp[np.arange(3), labels]
    weights = np.where(labels == 1, w, 1.0)
    want = (per * weights).sum() / 3  # 除以 N
    t_logits = torch.tensor(logits, dtype=torch.float32)
    target = torch.zeros(3, 2)
    target[np.arange(3), labels] = 1.0
    mask = torch.ones(3, 2, dtype=torch.bool)
    got = weighted_soft_ce_loss(t_logits, target, mask, w)
    assert got.item() == pytest.approx(float(want), rel=1e-5)
