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
