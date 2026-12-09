"""predict/evaluate 输入边界与空评论回退的测试（不加载模型）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hotel_sentiment.evaluate import build_row
from hotel_sentiment.metrics import predict_labels
from hotel_sentiment.predict import (
    FALLBACK_PROB_POSITIVE,
    fallback_mask,
    is_empty_review,
    read_prediction_input,
)


def write_csv(tmp_path, df: pd.DataFrame, name="in.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def test_read_input_normalizes_nan_and_keeps_nonempty(tmp_path):
    df = pd.DataFrame({"id": ["a", "b", "c"], "review": ["房间不错", np.nan, "  "]})
    out = read_prediction_input(write_csv(tmp_path, df))
    # NaN 写出为空字段 → 读回 ""（回退）；非空与纯空白逐位不变
    assert out["review"].tolist() == ["房间不错", "", "  "]
    assert fallback_mask(out["review"].tolist()).tolist() == [False, True, True]


@pytest.mark.parametrize("literal", ["NA", "NULL", "None", "nan", "N/A", "null", "NaN"])
def test_literal_na_strings_are_real_reviews(tmp_path, literal):
    """字面 NA/NULL/None/nan/N/A/null 是合法评论文本，不得误算 empty。"""
    df = pd.DataFrame({"id": ["x"], "review": [literal]})
    out = read_prediction_input(write_csv(tmp_path, df, "literal.csv"))
    assert out["review"].tolist() == [literal]
    assert fallback_mask(out["review"].tolist()).tolist() == [False]


def test_truly_empty_field_still_falls_back(tmp_path):
    p = tmp_path / "empty_field.csv"
    p.write_text("id,review\nx,\ny,好\n", encoding="utf-8")
    out = read_prediction_input(p)
    assert out["review"].tolist() == ["", "好"]
    assert fallback_mask(out["review"].tolist()).tolist() == [True, False]


def test_empty_file_rejected(tmp_path):
    p = write_csv(tmp_path, pd.DataFrame(columns=["id", "review"]))
    with pytest.raises(ValueError, match="空文件|没有任何数据行"):
        read_prediction_input(p)


def test_duplicate_id_rejected(tmp_path):
    df = pd.DataFrame({"id": ["x", "x"], "review": ["好", "差"]})
    with pytest.raises(ValueError, match="重复 id"):
        read_prediction_input(write_csv(tmp_path, df))


def test_missing_column_rejected(tmp_path):
    df = pd.DataFrame({"id": ["x"], "text": ["好"]})
    with pytest.raises(ValueError, match="缺少列"):
        read_prediction_input(write_csv(tmp_path, df))


def test_is_empty_review_rules():
    assert is_empty_review("")
    assert is_empty_review("   ")
    assert is_empty_review("\t\n ")
    assert is_empty_review("　")  # 全角空格 U+3000 本身即空白
    assert is_empty_review(" 　\t")
    assert not is_empty_review("差")
    assert not is_empty_review(" 差 ")
    assert not is_empty_review("NA")  # 字面 NA 非空


def test_fallback_probability_and_label_rule():
    """回退口径：prob=0.5 → predict_labels 判 1，confidence=0.5。"""
    assert FALLBACK_PROB_POSITIVE == 0.5
    assert int(predict_labels([0.5])[0]) == 1
    row = build_row("e1", "", 1, 0.5, 0.0)
    assert row["prediction"] == 1
    assert row["confidence"] == 0.5
    assert row["prob_positive"] == 0.5 and row["prob_negative"] == 0.5
    assert row["correct"] == 1  # 标签 1 时回退恰好“正确”
    row0 = build_row("e2", "  ", 0, 0.5, 0.0)
    assert row0["prediction"] == 1 and row0["correct"] == 0


def test_fallback_mask_mixed_order_preserved():
    reviews = ["好", "", "差", "   ", "一般般"]
    mask = fallback_mask(reviews)
    assert mask.tolist() == [False, True, False, True, False]
    assert len(mask) == len(reviews)


def test_read_input_accepts_utf8_bom(tmp_path):
    """测试输入可能带 UTF-8 BOM；id 列不得混入 \\ufeff。"""
    p = tmp_path / "bom.csv"
    p.write_bytes("id,review\nS1,房间不错\n".encode("utf-8-sig"))
    out = read_prediction_input(p)
    assert out.columns.tolist() == ["id", "review"]
    assert out["id"].tolist() == ["S1"]


def test_predict_csv_rejects_bad_topic_and_batch_before_model_load(tmp_path):
    """topic/batch_size 校验发生在模型加载之前，非法值直接报错。"""
    from hotel_sentiment.predict import predict_csv

    with pytest.raises(ValueError, match="topic"):
        predict_csv("m", "r", "i.csv", "o.csv", topic=2)
    with pytest.raises(ValueError, match="batch_size"):
        predict_csv("m", "r", "i.csv", "o.csv", batch_size=4)


def test_predict_with_fallback_timed_rejects_bad_batch():
    from hotel_sentiment.predict import predict_with_fallback_timed

    with pytest.raises(ValueError, match="batch_size"):
        predict_with_fallback_timed(None, ["好"], 1.0, 192, 512, batch_size=3)
