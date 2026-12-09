"""中文二分类选项顺序（位置偏置）诊断：问题变体与按选项 key 的 target 构造。

背景：Laya 决策头按选项槽位（slot）打分，训练与推理都把选项按 criteria
键序呈现，模型可能学到位置先验。本模块提供：

- 三个问题变体：``current``（与 ``modeling.SENTIMENT_QUESTION`` 完全一致，
  同一对象）、``concise``（精简措辞）、``current_reversed``（措辞不变，
  criteria 顺序反转为 negative, positive）；
- ``build_question_items``：通用 item 构建，target 按选项 key 映射到槽位，
  不硬编码 "槽位 0 = positive"；
- 选项概率 -> 正类概率的换算、两顺序预测翻转 / 概率偏移统计，
  以及仅作诊断的两顺序概率平均。

本模块只做编码与纯 numpy 统计，不触发模型前向；评测入口在
``scripts/evaluate_prompt_order.py``。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from laya.train import encode_state, make_item, to_internal

from .modeling import (
    ANSWER_TO_LABEL,
    DEFAULT_HEAD_MAX_LEN,
    MAX_LEN,
    NEG_ANSWER,
    POS_ANSWER,
    SENTIMENT_QUESTION,
)

#: 当前问题：与训练/正式评测完全相同（同一对象，禁止复制文本产生漂移）。
QUESTION_CURRENT: dict[str, Any] = SENTIMENT_QUESTION

#: 精简措辞变体：同一语义，更短的指令与选项描述，选项顺序不变。
QUESTION_CONCISE: dict[str, Any] = {
    "type": "choice",
    "instructions": "判断酒店评论情感",
    "criteria": {
        POS_ANSWER: "满意或推荐",
        NEG_ANSWER: "不满意或抱怨",
    },
}

#: 选项顺序反转：措辞与 current 逐字一致，仅 criteria 顺序为 negative, positive。
QUESTION_CURRENT_REVERSED: dict[str, Any] = {
    "type": "choice",
    "instructions": SENTIMENT_QUESTION["instructions"],
    "criteria": {
        NEG_ANSWER: SENTIMENT_QUESTION["criteria"][NEG_ANSWER],
        POS_ANSWER: SENTIMENT_QUESTION["criteria"][POS_ANSWER],
    },
}

#: 变体注册表；评测脚本按名字选择。
QUESTIONS: dict[str, dict[str, Any]] = {
    "current": QUESTION_CURRENT,
    "concise": QUESTION_CONCISE,
    "current_reversed": QUESTION_CURRENT_REVERSED,
}

#: 标签 -> 选项 key（ANSWER_TO_LABEL 的逆映射：1->positive, 0->negative）。
LABEL_TO_ANSWER: dict[int, str] = {v: k for k, v in ANSWER_TO_LABEL.items()}


def option_keys(question: dict[str, Any]) -> list[str]:
    """问题内部选项顺序（criteria 键序），并要求恰好覆盖正/负两个 key。"""
    keys = list(question["criteria"].keys())
    answers = sorted(LABEL_TO_ANSWER.values())
    if sorted(map(str, keys)) != answers:
        raise ValueError(f"二分类问题的 criteria 键必须恰好为 {answers}，得到 {keys}")
    return keys


def target_for_label(question: dict[str, Any], label: int) -> list[float]:
    """按选项 key 构造 one-hot target：槽位顺序跟随 criteria 键序。

    例如 reversed 问题（negative 在前）下 label=1 的 target 是 [0.0, 1.0]，
    而不是硬编码的 [1.0, 0.0]。
    """
    if int(label) not in LABEL_TO_ANSWER:
        raise ValueError(f"label 只能为 0/1，得到 {label!r}")
    answer = LABEL_TO_ANSWER[int(label)]
    return [1.0 if k == answer else 0.0 for k in option_keys(question)]


def build_question_items(
    tok,
    reviews: list[str],
    labels: list[int],
    question: dict[str, Any],
    max_len: int = MAX_LEN,
    head_max_len: int = DEFAULT_HEAD_MAX_LEN,
    ids: list[Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """把 (review, label) 列表按任意问题变体编码为 laya item。

    target 按选项 key 映射（见 ``target_for_label``），与选项在 criteria 中的
    位置无关。返回 ``(items, valid, skipped)``：

    - ``items``：可训练/可前向的 laya item；
    - ``valid``：与 items 一一对应的映射 ``{"index", "id", "label"}``，
      ``index`` 是原列表下标，``id`` 缺省为下标；
    - ``skipped``：``empty_text``（空或纯空白评论）与 ``invalid``
      （laya 无法编码）计数。
    """
    if len(reviews) != len(labels):
        raise ValueError(f"reviews/labels 长度不一致: {len(reviews)} vs {len(labels)}")
    if ids is None:
        ids = list(range(len(reviews)))
    if len(ids) != len(reviews):
        raise ValueError(f"ids 与 reviews 长度不一致: {len(ids)} vs {len(reviews)}")
    q = to_internal("sentiment", question)
    items: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    skipped = {"empty_text": 0, "invalid": 0}
    for i, (rid, review, label) in enumerate(zip(ids, reviews, labels)):
        if not isinstance(review, str) or not review.strip():
            skipped["empty_text"] += 1
            continue
        target = target_for_label(question, label)
        state_ids = encode_state(tok, review, max_len)
        item, _reason = make_item(tok, q, target, state_ids, head_max_len, max_len)
        if item is None:
            skipped["invalid"] += 1
            continue
        items.append(item)
        valid.append({"index": i, "id": rid, "label": int(label)})
    return items, valid, skipped


def positive_column(question: dict[str, Any]) -> int:
    """正类（positive）在选项槽位中的列号；reversed 问题为 1。"""
    return option_keys(question).index(POS_ANSWER)


def option_probs_to_prob_positive(
    option_probs: np.ndarray, question: dict[str, Any]
) -> np.ndarray:
    """把按选项槽位的 (N, K) 概率换算成正类概率 (N,)；列号按 key 查，不硬编码。"""
    probs = np.asarray(option_probs, dtype=np.float64)
    keys = option_keys(question)
    if probs.ndim != 2 or probs.shape[1] != len(keys):
        raise ValueError(f"option_probs 形状应为 (N, {len(keys)})，得到 {probs.shape}")
    return probs[:, positive_column(question)]


def _as_prob_vector(p, name: str) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} 为空")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{name} 必须位于 [0, 1]")
    return arr


def compare_prob_orders(
    prob_pos_a: np.ndarray,
    prob_pos_b: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """比较同一批样本在两个选项顺序下的正类概率：预测翻转率与概率偏移。

    预测口径与 ``metrics.predict_labels`` 一致（``p >= threshold`` 判正）。
    偏移定义为 ``b - a``（如 reversed - current），同时报告绝对偏移。
    """
    a = _as_prob_vector(prob_pos_a, "prob_pos_a")
    b = _as_prob_vector(prob_pos_b, "prob_pos_b")
    if a.shape != b.shape:
        raise ValueError(f"两个概率向量形状不一致: {a.shape} vs {b.shape}")
    pred_a = a >= threshold
    pred_b = b >= threshold
    flipped = pred_a != pred_b
    shift = b - a
    abs_shift = np.abs(shift)
    return {
        "n": int(a.size),
        "threshold": float(threshold),
        "n_flipped": int(flipped.sum()),
        "flip_rate": float(flipped.mean()),
        "n_flipped_to_positive": int((~pred_a & pred_b).sum()),
        "n_flipped_to_negative": int((pred_a & ~pred_b).sum()),
        "mean_abs_prob_shift": float(abs_shift.mean()),
        "max_abs_prob_shift": float(abs_shift.max()),
        "mean_signed_prob_shift": float(shift.mean()),
    }


def average_prob_orders(prob_pos_a: np.ndarray, prob_pos_b: np.ndarray) -> np.ndarray:
    """两个选项顺序的正类概率逐条平均（仅诊断用，不代表任何正式口径）。"""
    a = _as_prob_vector(prob_pos_a, "prob_pos_a")
    b = _as_prob_vector(prob_pos_b, "prob_pos_b")
    if a.shape != b.shape:
        raise ValueError(f"两个概率向量形状不一致: {a.shape} vs {b.shape}")
    return (a + b) / 2.0
