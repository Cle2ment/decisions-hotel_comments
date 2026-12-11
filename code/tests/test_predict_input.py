"""predict/evaluate 输入边界与空评论回退的测试（不加载模型）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluate import build_row
from metrics import predict_labels
from predict import (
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


def test_leading_zero_id_is_preserved_as_text(tmp_path):
    p = tmp_path / "leading_zero.csv"
    p.write_text("id,review\n001,好\n", encoding="utf-8")
    out = read_prediction_input(p)
    assert out["id"].tolist() == ["001"]
    assert isinstance(out["id"].iloc[0], str)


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
    from predict import predict_csv

    with pytest.raises(ValueError, match="topic"):
        predict_csv("m", "r", "i.csv", "o.csv", topic=2)
    with pytest.raises(ValueError, match="batch_size"):
        predict_csv("m", "r", "i.csv", "o.csv", batch_size=4)


def test_predict_with_fallback_timed_rejects_bad_batch():
    from predict import predict_with_fallback_timed

    with pytest.raises(ValueError, match="batch_size"):
        predict_with_fallback_timed(None, ["好"], 1.0, 192, 512, batch_size=3)


# ---------------------------------------------------------------- 预热


class _WarmupFakeTokenizer:
    """字符 -> id 的确定性假 tokenizer（与 test_option_order_inference 同一形状）。"""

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


class _WarmupFakeModel:
    """假决策头：记录前向次数与批大小。"""

    def __init__(self):
        self.calls = 0
        self.batch_sizes = []

    def eval(self):
        return self

    def __call__(self, input_ids, *args, **kwargs):
        import torch

        self.calls += 1
        self.batch_sizes.append(int(input_ids.shape[0]))
        logits = torch.tensor([[3.0, -3.0]], dtype=torch.float32)
        return logits.repeat(int(input_ids.shape[0]), 1), None


class _WarmupFakeAgent:
    """CPU 假 agent：接口与 laya Agent 对齐（model/tok/device）。"""

    def __init__(self):
        import torch

        self.model = _WarmupFakeModel()
        self.tok = _WarmupFakeTokenizer()
        self.device = torch.device("cpu")


def _warmup_config(**extra):
    cfg = {"max_len": 512, "head_max_len": 192}
    cfg.update(extra)
    return cfg


def test_warmup_agent_default_single_order_single_forward():
    """空配置默认单顺序：预热只前向一次 batch=1，返回正秒数。"""
    from predict import warmup_agent

    agent = _WarmupFakeAgent()
    seconds = warmup_agent(agent, _warmup_config(), 1.0)
    assert seconds > 0
    assert agent.model.calls == 1
    assert agent.model.batch_sizes == [1]


def test_warmup_agent_dual_order_merged_batch2_forward():
    """双顺序配置：预热把两个顺序合并为 batch=2 一次前向。"""
    from predict import warmup_agent

    agent = _WarmupFakeAgent()
    warmup_agent(
        agent,
        _warmup_config(inference_option_order="average_current_reversed"),
        1.0,
    )
    assert agent.model.calls == 1
    assert agent.model.batch_sizes == [2]


def test_warmup_agent_uses_fixed_non_dataset_review():
    """预热评论是固定常量，且非空（不会被回退逻辑跳过）。"""
    from predict import WARMUP_REVIEW, is_empty_review

    assert isinstance(WARMUP_REVIEW, str)
    assert not is_empty_review(WARMUP_REVIEW)


def test_warmup_agent_rejects_invalid_option_order():
    from predict import warmup_agent

    with pytest.raises(ValueError, match="inference_option_order"):
        warmup_agent(
            _WarmupFakeAgent(), _warmup_config(inference_option_order="reversed"), 1.0
        )


# ---------------------------------------------------------------- TF32


def test_resolve_allow_tf32_default_off_and_validation():
    from predict import resolve_allow_tf32

    assert resolve_allow_tf32({}) is False  # 默认 FP32 highest，不启用 TF32
    assert resolve_allow_tf32({"allow_tf32": True}) is True
    assert resolve_allow_tf32({"allow_tf32": False}) is False
    for bad in ("yes", 1, 0, None):
        with pytest.raises(TypeError, match="allow_tf32"):
            resolve_allow_tf32({"allow_tf32": bad})


def test_enable_tf32_sets_flags_explicitly():
    """enable_tf32 只在显式调用时生效；测试后恢复全局状态。"""
    import torch

    from predict import enable_tf32

    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        enable_tf32()
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


# ---------------------------------------------------------------- predict 路径 isotonic 校准


class _StubBaselinePipeline:
    """假 baseline pipeline：predict_proba 返回固定正类概率。"""

    def __init__(self, prob: float = 0.3):
        self.prob = float(prob)
        self.classes_ = [0, 1]

    def predict_proba(self, texts):
        return np.tile([1.0 - self.prob, self.prob], (len(list(texts)), 1))


class _CountingCalibrator:
    """假校准器：恒等映射并记录调用次数（接口与 IsotonicRegression 一致）。"""

    def __init__(self):
        self.calls = 0

    def predict(self, p):
        self.calls += 1
        return np.asarray(p, dtype=np.float64)


def test_predict_timed_calibration_runs_per_row_and_on_fallback():
    """predict 路径：batch=1 时每条各校准一次（计时段内），空回退同样校准。"""
    from fusion import FusedBaseline, FusionConfig
    from predict import predict_with_fallback_timed

    calibrator = _CountingCalibrator()
    fusion = FusedBaseline(
        config=FusionConfig(
            method="weighted_probability",
            laya_weight=0.9,
            baseline_weight=0.1,
            baseline_model="stub.joblib",
            calibration_method="isotonic",
            calibration_model="stub_iso.joblib",
        ),
        pipeline=_StubBaselinePipeline(),
        calibrator=calibrator,
    )
    agent = _WarmupFakeAgent()
    probs, _, mask, latencies = predict_with_fallback_timed(
        agent, ["好", "", "差"], 1.0, 192, 512, fusion=fusion
    )
    assert mask.tolist() == [False, True, False]
    # 2 条非空（batch=1 逐条）+ 1 组空回退 = 3 次校准调用
    assert calibrator.calls == 3
    # 恒等校准器：概率与未校准的加权融合结果一致
    z = np.array([3.0, -3.0])
    p_high = float(np.exp(z - z.max())[0] / np.exp(z - z.max()).sum())
    np.testing.assert_allclose(
        probs[[0, 2], 0], [0.9 * p_high + 0.1 * 0.3] * 2, rtol=1e-9
    )
    assert probs[1, 0] == pytest.approx(0.9 * 0.5 + 0.1 * 0.3, rel=1e-12)
    assert latencies[1] == 0.0
    assert all(ms > 0 for ms in latencies[[0, 2]])


def test_predict_timed_default_without_fusion_unchanged():
    """默认（无 fusion/校准器）：概率与回退口径与既有行为逐位一致。"""
    from predict import predict_with_fallback_timed

    agent = _WarmupFakeAgent()
    probs, preds, mask, _ = predict_with_fallback_timed(
        agent, ["好", ""], 1.0, 192, 512
    )
    assert mask.tolist() == [False, True]
    # 假模型 logits [3,-3] → P_HIGH
    z = np.array([3.0, -3.0])
    p_high = float(np.exp(z - z.max())[0] / np.exp(z - z.max()).sum())
    np.testing.assert_allclose(probs[0, 0], p_high, rtol=1e-9)
    assert probs[1].tolist() == [0.5, 0.5]
    np.testing.assert_array_equal(preds, [1, 1])
