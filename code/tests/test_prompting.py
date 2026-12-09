"""prompting 的选项顺序 / target 映射 / 翻转与概率平均口径测试（假 tokenizer，不下载权重）。"""

from __future__ import annotations

import numpy as np
import pytest

from hotel_sentiment.metrics import compute_metrics, predict_labels
from hotel_sentiment.modeling import SENTIMENT_QUESTION
from hotel_sentiment.prompting import (
    QUESTION_CONCISE,
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    QUESTIONS,
    average_prob_orders,
    build_question_items,
    compare_prob_orders,
    option_keys,
    option_probs_to_prob_positive,
    target_for_label,
)


class FakeTokenizer:
    """字符 -> id 的确定性假 tokenizer，满足 laya build_head/encode_state 接口。"""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    mask_token = "[MASK]"
    mask_token_id = 4

    def __call__(
        self, text, add_special_tokens=True, truncation=False, max_length=None
    ):
        assert self.mask_token not in text  # laya 各路径应先清洗 mask token
        ids = [ord(c) % 200 + 10 for c in text]  # 10..209，避开特殊 token id
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


# ---------------------------------------------------------------- 问题变体定义


def test_current_question_is_modeling_question():
    """current 必须与 modeling.SENTIMENT_QUESTION 完全一致（同一对象，禁止漂移）。"""
    assert QUESTION_CURRENT is SENTIMENT_QUESTION
    assert QUESTIONS["current"] is SENTIMENT_QUESTION


def test_reversed_question_same_wording_opposite_order():
    assert option_keys(QUESTION_CURRENT) == ["positive", "negative"]
    assert option_keys(QUESTION_CURRENT_REVERSED) == ["negative", "positive"]
    assert (
        QUESTION_CURRENT_REVERSED["instructions"] == SENTIMENT_QUESTION["instructions"]
    )
    for key in ("positive", "negative"):
        assert (
            QUESTION_CURRENT_REVERSED["criteria"][key]
            == SENTIMENT_QUESTION["criteria"][key]
        )


def test_concise_question_wording():
    assert QUESTION_CONCISE["instructions"] == "判断酒店评论情感"
    assert QUESTION_CONCISE["criteria"] == {
        "positive": "满意或推荐",
        "negative": "不满意或抱怨",
    }
    assert option_keys(QUESTION_CONCISE) == ["positive", "negative"]


def test_option_keys_rejects_non_binary_question():
    bad = {"type": "choice", "instructions": "x", "criteria": {"positive": "y"}}
    with pytest.raises(ValueError, match="criteria"):
        option_keys(bad)


# ---------------------------------------------------------------- target 映射


def test_target_maps_by_option_key_not_position():
    """target 槽位跟随 criteria 键序：reversed 下正类落在槽位 1。"""
    assert target_for_label(QUESTION_CURRENT, 1) == [1.0, 0.0]
    assert target_for_label(QUESTION_CURRENT, 0) == [0.0, 1.0]
    assert target_for_label(QUESTION_CURRENT_REVERSED, 1) == [0.0, 1.0]
    assert target_for_label(QUESTION_CURRENT_REVERSED, 0) == [1.0, 0.0]


def test_target_rejects_invalid_label():
    with pytest.raises(ValueError, match="label"):
        target_for_label(QUESTION_CURRENT, 2)


def test_build_question_items_targets_follow_criteria_order():
    tok = FakeTokenizer()
    for question in (QUESTION_CURRENT, QUESTION_CURRENT_REVERSED):
        items, valid, skipped = build_question_items(
            tok, ["房间很干净，推荐", "太吵了，不满意"], [1, 0], question
        )
        assert skipped == {"empty_text": 0, "invalid": 0}
        assert len(items) == 2 and len(valid) == 2
        keys = list(items[0]["q"]["crit"].keys())
        assert keys == option_keys(question)
        for item, entry in zip(items, valid):
            # target 的 1 必须落在该样本标签对应 key 的槽位上
            want_slot = keys.index("positive" if entry["label"] == 1 else "negative")
            assert item["target"] == [
                1.0 if s == want_slot else 0.0 for s in range(len(keys))
            ]


def test_build_question_items_skips_empty_and_maps_ids():
    tok = FakeTokenizer()
    reviews = ["很好", "", "   ", "差"]
    labels = [1, 1, 0, 0]
    ids = ["a", "b", "c", "d"]
    items, valid, skipped = build_question_items(
        tok, reviews, labels, QUESTION_CURRENT_REVERSED, ids=ids
    )
    assert len(items) == 2
    assert skipped == {"empty_text": 2, "invalid": 0}
    assert valid == [
        {"index": 0, "id": "a", "label": 1},
        {"index": 3, "id": "d", "label": 0},
    ]
    # 空评论不占用 items；有效样本的 target 仍按 reversed 键序映射
    assert items[0]["target"] == [0.0, 1.0]  # 正类 -> positive 在槽位 1
    assert items[1]["target"] == [1.0, 0.0]  # 负类 -> negative 在槽位 0


def test_build_question_items_rejects_length_mismatch():
    tok = FakeTokenizer()
    with pytest.raises(ValueError, match="长度不一致"):
        build_question_items(tok, ["a"], [1, 0], QUESTION_CURRENT)
    with pytest.raises(ValueError, match="长度不一致"):
        build_question_items(tok, ["a"], [1], QUESTION_CURRENT, ids=["x", "y"])


# ---------------------------------------------------------------- 概率换算


def test_option_probs_to_prob_positive_uses_key_position():
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    np.testing.assert_allclose(
        option_probs_to_prob_positive(probs, QUESTION_CURRENT), [0.8, 0.3]
    )
    np.testing.assert_allclose(
        option_probs_to_prob_positive(probs, QUESTION_CURRENT_REVERSED), [0.2, 0.7]
    )
    with pytest.raises(ValueError, match="形状"):
        option_probs_to_prob_positive(np.zeros((2, 3)), QUESTION_CURRENT)


# ---------------------------------------------------------------- 翻转 / 偏移 / 平均


def test_compare_prob_orders_flip_counts_and_shift():
    a = np.array([0.7, 0.4, 0.6])
    b = np.array([0.3, 0.6, 0.55])
    stats = compare_prob_orders(a, b)
    assert stats["n"] == 3
    assert stats["n_flipped"] == 2
    assert stats["flip_rate"] == pytest.approx(2 / 3)
    assert stats["n_flipped_to_positive"] == 1  # 0.4 -> 0.6
    assert stats["n_flipped_to_negative"] == 1  # 0.7 -> 0.3
    shifts = np.array([-0.4, 0.2, -0.05])
    assert stats["mean_abs_prob_shift"] == pytest.approx(np.abs(shifts).mean())
    assert stats["max_abs_prob_shift"] == pytest.approx(0.4)
    assert stats["mean_signed_prob_shift"] == pytest.approx(shifts.mean())


def test_compare_prob_orders_threshold_matches_metrics():
    """p == 0.5 判正，与 metrics.predict_labels 同口径。"""
    stats = compare_prob_orders(np.array([0.5]), np.array([0.49]))
    assert stats["n_flipped"] == 1
    assert stats["n_flipped_to_negative"] == 1
    assert int(predict_labels(np.array([0.5]))[0]) == 1


def test_compare_prob_orders_no_flip_identical():
    p = np.array([0.9, 0.1])
    stats = compare_prob_orders(p, p)
    assert stats["n_flipped"] == 0 and stats["flip_rate"] == 0.0
    assert stats["mean_abs_prob_shift"] == 0.0


def test_compare_prob_orders_rejects_bad_input():
    with pytest.raises(ValueError, match="形状"):
        compare_prob_orders(np.array([0.5, 0.5]), np.array([0.5]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compare_prob_orders(np.array([1.5]), np.array([0.5]))
    with pytest.raises(ValueError, match="为空"):
        compare_prob_orders(np.array([]), np.array([]))


def test_average_prob_orders_is_elementwise_mean():
    a = np.array([0.8, 0.2])
    b = np.array([0.4, 0.6])
    np.testing.assert_allclose(average_prob_orders(a, b), [0.6, 0.4])
    with pytest.raises(ValueError, match="形状"):
        average_prob_orders(a, np.array([0.5]))


def test_averaged_probs_feed_metrics_diagnostic():
    """平均概率可直接进 compute_metrics（诊断口径），手算对照。"""
    y = [1, 0]
    avg = average_prob_orders(np.array([0.8, 0.4]), np.array([0.6, 0.2]))
    m = compute_metrics(y, avg)
    assert m["n_samples"] == 2
    assert m["accuracy"] == pytest.approx(1.0)  # 平均后 [0.7, 0.3] 全部判对
    assert m["macro_f1"] == pytest.approx(1.0)
