"""evaluate 逐条结果组装的一致性测试（不加载模型）。"""

from __future__ import annotations

from hotel_sentiment.evaluate import ROW_COLUMNS, build_row
from hotel_sentiment.metrics import predict_labels


def test_build_row_fields_and_columns():
    row = build_row("v-1", "房间不错", 1, 0.8, 12.3456)
    assert list(row.keys()) == ROW_COLUMNS
    assert row["prob_negative"] == round(1 - 0.8, 6)
    assert row["prob_positive"] == 0.8
    assert row["prediction"] == 1
    assert row["confidence"] == 0.8
    assert row["correct"] == 1
    assert row["latency_ms"] == 12.346


def test_build_row_prediction_matches_metrics_rule():
    """prediction 必须与 metrics.predict_labels 同口径（阈值 0.5，>= 为正）。"""
    for p in (0.2, 0.49, 0.5, 0.51, 0.9):
        row = build_row("x", "r", 0, p, 1.0)
        assert row["prediction"] == int(predict_labels([p])[0]), p
    # 阈值边界 0.5 判正
    assert build_row("x", "r", 1, 0.5, 1.0)["prediction"] == 1


def test_build_row_correct_flag():
    assert build_row("x", "r", 0, 0.3, 1.0)["correct"] == 1  # 预测 0，标签 0
    assert build_row("x", "r", 0, 0.7, 1.0)["correct"] == 0  # 预测 1，标签 0


def test_evaluate_rows_dual_order_merged_forward_with_fusion():
    """双顺序合并前向 + fusion：每条评论 1 次 batch=2 前向，概率按权重融合。"""
    import numpy as np
    import torch

    from hotel_sentiment.evaluate import evaluate_rows
    from hotel_sentiment.fusion import FusedBaseline, FusionConfig
    from hotel_sentiment.predict import OPTION_ORDER_AVERAGE_CURRENT_REVERSED

    class FakeTokenizer:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2
        mask_token = "[MASK]"
        mask_token_id = 4

        def __call__(
            self, text, add_special_tokens=True, truncation=False, max_length=None
        ):
            ids = [ord(c) % 200 + 10 for c in text]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            return {"input_ids": ids}

    class SlotConstantModel:
        """假决策头：恒返回槽位序 logits [3.0, -3.0]，记录前向次数与批大小。"""

        def __init__(self):
            self.calls = 0
            self.batch_sizes = []

        def eval(self):
            return self

        def __call__(self, input_ids, *args, **kwargs):
            self.calls += 1
            self.batch_sizes.append(int(input_ids.shape[0]))
            logits = torch.tensor([[3.0, -3.0]], dtype=torch.float32)
            return logits.repeat(int(input_ids.shape[0]), 1), None

    class FakeAgent:
        def __init__(self):
            self.model = SlotConstantModel()
            self.tok = FakeTokenizer()
            self.device = torch.device("cpu")

    class StubBaseline:
        def __init__(self, prob: float = 0.3):
            self.prob = prob
            self.classes_ = [0, 1]

        def predict_proba(self, texts):
            return np.tile([1.0 - self.prob, self.prob], (len(list(texts)), 1))

    z = np.array([3.0, -3.0]) - 3.0
    e = np.exp(z)
    p_high, p_low = (e / e.sum()).tolist()
    p_avg = (p_high + p_low) / 2.0

    agent = FakeAgent()
    fusion = FusedBaseline(
        config=FusionConfig(
            method="weighted_probability",
            laya_weight=0.9,
            baseline_weight=0.1,
            baseline_model="stub.joblib",
        ),
        pipeline=StubBaseline(),
    )
    probs, latencies = evaluate_rows(
        agent,
        ["房间不错", "太差了"],
        [1, 0],
        1.0,  # temperature
        512,  # max_len
        192,  # head_max_len
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        fusion=fusion,
    )
    assert agent.model.calls == 2  # 每条评论 1 次合并前向（batch=2）
    assert agent.model.batch_sizes == [2, 2]
    np.testing.assert_allclose(probs, [0.9 * p_avg + 0.1 * 0.3] * 2, rtol=1e-9)
    assert all(ms > 0 for ms in latencies)
