"""inference_option_order / decision_threshold 推理配置的集成测试。

全部使用假 tokenizer + 假决策头（CPU，不加载真实模型，不触 GPU、不联网）：
假模型始终返回槽位序 logits [3.0, -3.0]，current 问题（槽位0=positive）与
reversed 问题（槽位0=negative）共用同一 logits，因此：
- current 的 prob_positive = P_HIGH（取槽位 0）；
- reversed 的 prob_positive = P_LOW（按选项 key 取槽位 1）；
- average_current_reversed 的 prob_positive = (P_HIGH + P_LOW) / 2 ≈ 0.5。
若实现把 reversed 的正类列硬编码为槽位 0，平均值会≈P_HIGH 而非 0.5，
本文件据此验证“positive 列按 key 查”。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from hotel_sentiment.evaluate import evaluate_rows, evaluate_split
from hotel_sentiment.metrics import predict_labels
from hotel_sentiment.predict import (
    DEFAULT_DECISION_THRESHOLD,
    OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    OPTION_ORDER_CHOICES,
    OPTION_ORDER_CURRENT,
    average_option_order_probs,
    predict_probs,
    predict_reviews,
    predict_with_fallback,
    predict_with_fallback_timed,
    resolve_inference_options,
)

MAX_LEN = 512
HEAD_MAX_LEN = 192
TEMPERATURE = 1.0


def _ref_softmax_pair(
    pos_logit: float = 3.0, neg_logit: float = -3.0, temperature: float = 1.0
) -> tuple[float, float]:
    """测试侧独立参考 softmax（与实现代码无关）。"""
    z = np.array([pos_logit, neg_logit], dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    p = e / e.sum()
    return float(p[0]), float(p[1])


P_HIGH, P_LOW = _ref_softmax_pair()
P_AVG = (P_HIGH + P_LOW) / 2.0


class FakeTokenizer:
    """字符 -> id 的确定性假 tokenizer（与 test_prompting 同一形状）。"""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    mask_token = "[MASK]"
    mask_token_id = 4

    def __call__(
        self, text, add_special_tokens=True, truncation=False, max_length=None
    ):
        assert self.mask_token not in text
        ids = [ord(c) % 200 + 10 for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


class SlotConstantModel:
    """假决策头：始终返回槽位序 logits [3.0, -3.0]，记录前向次数与批大小。"""

    def __init__(self):
        self.calls = 0
        self.batch_sizes: list[int] = []

    def eval(self):
        return self

    def __call__(
        self,
        input_ids,
        attention_mask,
        marker_pos,
        marker_mask,
        qtype,
        detach_encoder=False,
    ):
        self.calls += 1
        self.batch_sizes.append(int(input_ids.shape[0]))
        logits = torch.tensor([[3.0, -3.0]], dtype=torch.float32)
        return logits.repeat(int(input_ids.shape[0]), 1), None


class FakeAgent:
    """CPU 假 agent：接口与 laya Agent 对齐（model/tok/device）。"""

    def __init__(self):
        self.model = SlotConstantModel()
        self.tok = FakeTokenizer()
        self.device = torch.device("cpu")


# ---------------------------------------------------------------- 配置解析


def test_resolve_defaults_match_existing_behavior():
    """缺省即 current / 0.5，且 choices 顺序符合规格。"""
    assert resolve_inference_options({}) == (OPTION_ORDER_CURRENT, 0.5)
    assert OPTION_ORDER_CHOICES == ("current", "average_current_reversed")
    assert DEFAULT_DECISION_THRESHOLD == 0.5


def test_resolve_reads_both_config_keys():
    cfg = {
        "inference_option_order": OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        "decision_threshold": 0.75,
    }
    assert resolve_inference_options(cfg) == (
        OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        0.75,
    )
    assert resolve_inference_options({"decision_threshold": 0}) == (
        OPTION_ORDER_CURRENT,
        0.0,
    )


@pytest.mark.parametrize(
    "cfg, exc, match",
    [
        ({"inference_option_order": "reversed"}, ValueError, "inference_option_order"),
        ({"inference_option_order": None}, ValueError, "inference_option_order"),
        ({"decision_threshold": 1.5}, ValueError, "decision_threshold"),
        ({"decision_threshold": -0.1}, ValueError, "decision_threshold"),
        ({"decision_threshold": "0.6"}, TypeError, "decision_threshold"),
        ({"decision_threshold": None}, TypeError, "decision_threshold"),
        ({"decision_threshold": True}, TypeError, "decision_threshold"),
    ],
)
def test_resolve_rejects_invalid_config(cfg, exc, match):
    with pytest.raises(exc, match=match):
        resolve_inference_options(cfg)


def test_resolve_rejects_nan_threshold():
    with pytest.raises(ValueError, match="decision_threshold"):
        resolve_inference_options({"decision_threshold": float("nan")})


# ---------------------------------------------------------------- 纯平均函数


def test_average_option_order_probs_is_elementwise_mean():
    a = np.array([[0.8, 0.2], [0.3, 0.7]])
    b = np.array([[0.2, 0.8], [0.5, 0.5]])
    np.testing.assert_allclose(
        average_option_order_probs(a, b), [[0.5, 0.5], [0.4, 0.6]]
    )
    with pytest.raises(ValueError, match="形状"):
        average_option_order_probs(a, np.zeros((1, 2)))
    with pytest.raises(ValueError, match="形状"):
        average_option_order_probs(np.zeros(2), np.zeros(2))


# ---------------------------------------------------------------- predict 路径


def test_default_option_order_forwards_current_once_per_review():
    """默认配置：每条非空评论只前向一次，概率与既有 predict_probs 逐位一致。"""
    agent = FakeAgent()
    reviews = ["房间不错", "太差了"]
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent, reviews, TEMPERATURE, HEAD_MAX_LEN, MAX_LEN
    )
    assert agent.model.calls == 2  # batch=1，每条一次
    assert agent.model.batch_sizes == [1, 1]
    assert mask.tolist() == [False, False]
    np.testing.assert_allclose(probs[:, 0], P_HIGH, rtol=1e-9)
    np.testing.assert_array_equal(
        probs, predict_probs(agent, reviews, TEMPERATURE, HEAD_MAX_LEN, MAX_LEN)
    )
    np.testing.assert_array_equal(preds, predict_labels(probs[:, 0]))
    assert all(ms > 0 for ms in latencies)
    # 显式传 current 与缺省完全一致
    agent2 = FakeAgent()
    probs2, preds2, mask2, _ = predict_with_fallback_timed(
        agent2,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_CURRENT,
    )
    np.testing.assert_array_equal(probs, probs2)
    np.testing.assert_array_equal(preds, preds2)
    np.testing.assert_array_equal(mask, mask2)
    assert agent2.model.calls == 2


def test_average_option_order_merges_two_orders_into_one_batch2_forward():
    """average + batch=1：current/reversed 合并为 batch=2 一次前向，概率为两顺序算术平均。"""
    agent = FakeAgent()
    reviews = ["房间不错", "太差了"]
    probs, preds, _mask, latencies = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    assert agent.model.calls == 2  # 每条评论 1 次合并前向（batch=2）
    assert agent.model.batch_sizes == [2, 2]
    np.testing.assert_allclose(probs[:, 0], P_AVG, rtol=1e-9)
    np.testing.assert_allclose(probs[:, 1], 1.0 - P_AVG, rtol=1e-9)  # 行概率和为 1
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, rtol=1e-12)
    np.testing.assert_array_equal(preds, predict_labels(probs[:, 0]))
    assert all(ms > 0 for ms in latencies)  # 耗时包含两个顺序


def test_average_merged_forward_matches_two_separate_forwards():
    """合并前向（batch=1）与逐顺序两批前向（batch=2 路径）概率口径一致。"""
    reviews = ["房间不错", "太差了", "卫生一般"]
    agent_merged = FakeAgent()
    probs_merged, _, _, _ = predict_with_fallback_timed(
        agent_merged,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        batch_size=1,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    agent_two = FakeAgent()
    probs_two, _, _, _ = predict_with_fallback_timed(
        agent_two,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        batch_size=2,  # 保持每个顺序一批（两批前向）
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    np.testing.assert_allclose(probs_merged, probs_two, rtol=1e-9)
    np.testing.assert_allclose(probs_merged[:, 0], P_AVG, rtol=1e-9)


def test_average_positive_column_follows_option_key():
    """reversed 的正类列必须按 key 查（槽位 1）；硬编码槽位 0 会得到≈P_HIGH。"""
    agent = FakeAgent()
    probs, _, _, _ = predict_with_fallback_timed(
        agent,
        ["房间不错"],
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    assert probs[0, 0] == pytest.approx(P_AVG, abs=1e-12)
    assert probs[0, 0] < 0.9  # 与“取错列”的 P_HIGH≈0.9975 明显区分


def test_average_with_batch_size_2_uses_same_chunk_for_both_orders():
    agent = FakeAgent()
    probs, _, mask, _ = predict_with_fallback_timed(
        agent,
        ["", "房间不错", "太差了"],  # 首行为空：不送模型
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        batch_size=2,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    assert mask.tolist() == [True, False, False]
    assert agent.model.calls == 2  # 每个顺序一次、每批 2 条；空行未占用批次
    assert agent.model.batch_sizes == [2, 2]
    assert probs[0].tolist() == [0.5, 0.5]  # 空行回退
    np.testing.assert_allclose(probs[1:, 0], P_AVG, rtol=1e-9)


def test_decision_threshold_applies_to_single_and_average_paths():
    agent = FakeAgent()
    # 单顺序：p=P_HIGH≈0.9975，阈值 0.999 判 0、0.99 判 1
    _, preds_hi, _, _ = predict_with_fallback_timed(
        agent, ["好"], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, decision_threshold=0.999
    )
    assert preds_hi.tolist() == [0]
    _, preds_lo, _, _ = predict_with_fallback_timed(
        agent, ["好"], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, decision_threshold=0.99
    )
    assert preds_lo.tolist() == [1]
    # 平均：p≈0.5，阈值 0.6 判 0、0.4 判 1
    _, preds_avg_hi, _, _ = predict_with_fallback_timed(
        agent,
        ["好"],
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        decision_threshold=0.6,
    )
    assert preds_avg_hi.tolist() == [0]
    _, preds_avg_lo, _, _ = predict_with_fallback_timed(
        agent,
        ["好"],
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        decision_threshold=0.4,
    )
    assert preds_avg_lo.tolist() == [1]


def test_empty_and_mixed_fallback_with_threshold():
    """空行不调用模型：prob 恒 0.5/0.5、latency=0，prediction 按同一阈值判定。"""
    agent = FakeAgent()
    reviews = ["好", "", "   ", "差"]
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    assert mask.tolist() == [False, True, True, False]
    assert agent.model.calls == 2  # 仅 2 条非空，各 1 次合并前向（batch=2）
    for i in (1, 2):
        assert probs[i].tolist() == [0.5, 0.5]
        assert latencies[i] == 0.0
    np.testing.assert_allclose(probs[[0, 3], 0], P_AVG, rtol=1e-9)
    # 默认阈值 0.5：平均概率 0.500…01 与回退 0.5 均判 1（与既有口径一致）
    np.testing.assert_array_equal(preds, [1, 1, 1, 1])
    # 统一阈值 0.75：平均概率与回退 0.5 均判 0
    _, preds_075, _, _ = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        decision_threshold=0.75,
    )
    np.testing.assert_array_equal(preds_075, [0, 0, 0, 0])


def test_predict_with_fallback_timed_rejects_invalid_config():
    with pytest.raises(ValueError, match="inference_option_order"):
        predict_with_fallback_timed(
            None, ["好"], 1.0, HEAD_MAX_LEN, MAX_LEN, option_order="reversed_only"
        )
    with pytest.raises(ValueError, match="decision_threshold"):
        predict_with_fallback_timed(
            None, ["好"], 1.0, HEAD_MAX_LEN, MAX_LEN, decision_threshold=1.5
        )
    # bool 按类型标注可传入，但校验明确拒绝（类型错误）
    with pytest.raises(TypeError, match="decision_threshold"):
        predict_with_fallback_timed(
            FakeAgent(),
            ["好"],
            1.0,
            HEAD_MAX_LEN,
            MAX_LEN,
            option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
            decision_threshold=True,
        )


# ---------------------------------------------------------------- evaluate 路径


def test_evaluate_rows_default_single_forward():
    agent = FakeAgent()
    reviews = ["房间不错", "太差了"]
    probs, latencies = evaluate_rows(
        agent, reviews, [1, 0], TEMPERATURE, MAX_LEN, HEAD_MAX_LEN
    )
    assert agent.model.calls == 2
    np.testing.assert_allclose(probs, [P_HIGH, P_HIGH], rtol=1e-9)
    assert all(ms > 0 for ms in latencies)


def test_evaluate_rows_average_merges_two_orders_into_one_batch2_forward():
    agent = FakeAgent()
    reviews = ["房间不错", "太差了"]
    probs, latencies = evaluate_rows(
        agent,
        reviews,
        [1, 0],
        TEMPERATURE,
        MAX_LEN,
        HEAD_MAX_LEN,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    )
    assert agent.model.calls == 2  # 每条评论 1 次合并前向
    assert agent.model.batch_sizes == [2, 2]
    np.testing.assert_allclose(probs, [P_AVG, P_AVG], rtol=1e-9)
    assert probs[0] == pytest.approx(0.5, abs=1e-9)  # positive 列按 key
    assert all(ms > 0 for ms in latencies)


def test_evaluate_rows_rejects_invalid_config():
    agent = FakeAgent()
    with pytest.raises(ValueError, match="inference_option_order"):
        evaluate_rows(
            agent,
            ["好"],
            [1],
            TEMPERATURE,
            MAX_LEN,
            HEAD_MAX_LEN,
            option_order="concise",
        )
    with pytest.raises(ValueError, match="decision_threshold"):
        evaluate_rows(
            agent,
            ["好"],
            [1],
            TEMPERATURE,
            MAX_LEN,
            HEAD_MAX_LEN,
            decision_threshold=2.0,
        )


# ---------------------------------------------------------------- evaluate_split 集成


def make_split_csv(tmp_path, rows, name="split.csv"):
    df = pd.DataFrame(rows, columns=["id", "review", "label"])
    p = tmp_path / name
    df.to_csv(p, index=False, encoding="utf-8")
    return p


def base_run_config(**extra):
    cfg = {
        "model_id": "fake-model",
        "revision": "0" * 40,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
    }
    cfg.update(extra)
    return cfg


def test_evaluate_split_reads_config_and_applies_threshold(tmp_path):
    """run config 的选项顺序与阈值贯穿逐条结果与指标，metadata 如实记录。"""
    agent = FakeAgent()
    split_csv = make_split_csv(
        tmp_path, [("s1", "房间不错", 1), ("s2", "", 0), ("s3", "太差", 0)]
    )
    metrics = evaluate_split(
        agent,
        base_run_config(
            inference_option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
            decision_threshold=0.75,
        ),
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out",
        "validation",
    )
    assert agent.model.calls == 2  # 2 条非空各 1 次合并前向；空行不送模型
    assert metrics["threshold"] == 0.75
    meta = metrics["metadata"]
    assert meta["inference_option_order"] == OPTION_ORDER_AVERAGE_CURRENT_REVERSED
    assert meta["decision_threshold"] == 0.75
    assert "合并前向" in meta["latency_scope"]
    assert meta["empty_review_fallback_count"] == 1

    pred = pd.read_csv(tmp_path / "out" / "validation_predictions.csv")
    assert pred.columns.tolist() == [
        "id",
        "review",
        "label",
        "prob_negative",
        "prob_positive",
        "prediction",
        "confidence",
        "correct",
        "latency_ms",
    ]
    by_id = pred.set_index("id")
    # 空行回退：prob 0.5/0.5、latency 0，prediction 按阈值 0.75 判 0
    row = by_id.loc["s2"]
    assert row["prob_positive"] == 0.5 and row["prob_negative"] == 0.5
    assert row["confidence"] == 0.5 and row["prediction"] == 0
    assert row["latency_ms"] == 0.0
    # 非空行：平均概率≈0.5，阈值 0.75 下判 0
    for rid in ("s1", "s3"):
        row = by_id.loc[rid]
        assert row["prob_positive"] == pytest.approx(round(P_AVG, 6), abs=1e-9)
        assert row["prediction"] == 0
        assert row["latency_ms"] > 0


def test_evaluate_split_default_config_matches_legacy_behavior(tmp_path):
    """缺省配置（current / 0.5）：非空行走单次前向、空行 prediction=1。"""
    agent = FakeAgent()
    split_csv = make_split_csv(
        tmp_path,
        [("s1", "房间不错", 1), ("s2", "", 0)],
        name="legacy.csv",
    )
    metrics = evaluate_split(
        agent,
        base_run_config(),
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out",
        "legacy",
    )
    assert agent.model.calls == 1  # 仅 1 条非空行单次前向
    assert metrics["threshold"] == 0.5
    meta = metrics["metadata"]
    assert meta["inference_option_order"] == OPTION_ORDER_CURRENT
    assert meta["decision_threshold"] == 0.5
    pred = pd.read_csv(tmp_path / "out" / "legacy_predictions.csv")
    by_id = pred.set_index("id")
    assert by_id.loc["s1", "prob_positive"] == pytest.approx(round(P_HIGH, 6), abs=1e-9)
    assert by_id.loc["s1", "prediction"] == 1
    assert by_id.loc["s2", "prob_positive"] == 0.5
    assert by_id.loc["s2", "prediction"] == 1  # 0.5 >= 0.5，与既有回退口径一致
    assert by_id.loc["s2", "latency_ms"] == 0.0


# ---------------------------------------------------------------- 旧 API 兼容


def test_legacy_apis_keep_signature_and_behavior():
    """predict_reviews / predict_with_fallback 不新增必填参数，行为不变。"""
    agent = FakeAgent()
    reviews = ["房间不错", ""]
    probs, _preds, mask = predict_with_fallback(
        agent, reviews, TEMPERATURE, HEAD_MAX_LEN, MAX_LEN
    )
    assert mask.tolist() == [False, True]
    np.testing.assert_allclose(probs[0], [P_HIGH, 1.0 - P_HIGH], rtol=1e-9)
    assert probs[1].tolist() == [0.5, 0.5]
    labels, confs = predict_reviews(
        agent, ["房间不错"], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN
    )
    np.testing.assert_array_equal(labels, [1])
    assert confs[0] == pytest.approx(P_HIGH, rel=1e-9)
