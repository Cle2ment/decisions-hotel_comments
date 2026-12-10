"""混合决策头（fusion）测试：配置校验、路径解析、加权融合与可选温度校准。

全部使用假 tokenizer + 假决策头与临时 sklearn 模型（CPU，不加载真实模型，
不触 GPU、不联网）。假决策头恒返回槽位序 logits [3.0, -3.0]：
- current 单顺序 prob_positive = P_HIGH ≈ 0.9975；
- 融合期望 p = w_laya * p_laya + w_baseline * p_baseline（可选再温度校准）。
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from hotel_sentiment import baseline
from hotel_sentiment.calibration import apply_temperature
from hotel_sentiment.evaluate import evaluate_rows, evaluate_split
from hotel_sentiment.fusion import (
    DEFAULT_REPO_ROOT,
    FusedBaseline,
    FusionConfig,
    fuse_probs,
    fusion_metadata,
    load_fused_baseline,
    load_fusion_baseline,
    resolve_baseline_path,
    validate_fusion_config,
)
from hotel_sentiment.predict import (
    OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    predict_with_fallback_timed,
)

MAX_LEN = 512
HEAD_MAX_LEN = 192
TEMPERATURE = 1.0
W_LAYA, W_BASE = 0.9, 0.1
FUSION_TEMPERATURE = 0.8258714443187212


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
    """字符 -> id 的确定性假 tokenizer（与 test_option_order_inference 同一形状）。"""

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


class StubBaseline:
    """假 baseline：predict_proba 返回固定正类概率，记录每次调用的文本。"""

    def __init__(self, prob: float = 0.3):
        self.prob = float(prob)
        self.calls: list[list[str]] = []
        self.classes_ = [0, 1]

    def predict_proba(self, texts):
        texts = [str(t) for t in texts]
        self.calls.append(texts)
        return np.tile([1.0 - self.prob, self.prob], (len(texts), 1))


def make_fusion(
    pipeline=None,
    temperature=None,
    laya_weight=W_LAYA,
    baseline_weight=W_BASE,
    method="weighted_probability",
    confidence_threshold=None,
):
    config = FusionConfig(
        method=method,
        laya_weight=laya_weight,
        baseline_weight=baseline_weight,
        baseline_model="stub.joblib",
        temperature=temperature,
        confidence_threshold=confidence_threshold,
    )
    return FusedBaseline(config=config, pipeline=pipeline or StubBaseline())


def make_tiny_pipeline(tmp_path, name="baseline_tfidf_logreg.joblib"):
    """训练并保存一个临时 TF-IDF Logistic 基线，返回 (pipeline, 绝对路径)。"""
    pipe = baseline.train(
        ["房间干净服务好", "太差了再也不来", "位置方便卫生好", "脏乱差投诉"],
        [1, 0, 1, 0],
        seed=0,
    )
    path = baseline.save_model(pipe, tmp_path / name)
    return pipe, path


def ref_fused_with_temperature(p: float, temperature: float) -> np.ndarray:
    """测试侧独立参考：融合概率 [p,1-p] 取 log（clip 1e-12）后做温度缩放。"""
    pair = np.clip(np.array([[p, 1.0 - p]], dtype=np.float64), 1e-12, None)
    return apply_temperature(np.log(pair), temperature)


def fusion_run_config(model_path, temperature=None, **extra):
    fusion = {
        "method": "weighted_probability",
        "laya_weight": W_LAYA,
        "baseline_weight": W_BASE,
        "baseline_model": str(model_path),
    }
    if temperature is not None:
        fusion["temperature"] = temperature
    cfg = {
        "model_id": "fake-model",
        "revision": "0" * 40,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "fusion": fusion,
    }
    cfg.update(extra)
    return cfg


# ---------------------------------------------------------------- 配置校验


def test_validate_fusion_config_default_absent():
    assert validate_fusion_config({}) is None
    assert validate_fusion_config({"fusion": None}) is None


def test_validate_fusion_config_valid_and_temperature_optional():
    cfg = validate_fusion_config(
        {
            "fusion": {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "artifacts/final/baseline/baseline_tfidf_logreg.joblib",
            }
        }
    )
    assert cfg == FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="artifacts/final/baseline/baseline_tfidf_logreg.joblib",
        temperature=None,
    )
    cfg_t = validate_fusion_config(
        {
            "fusion": {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": FUSION_TEMPERATURE,
            }
        }
    )
    assert cfg_t is not None
    assert cfg_t.temperature == pytest.approx(FUSION_TEMPERATURE, rel=1e-12)


@pytest.mark.parametrize(
    "fusion, exc, match",
    [
        ("weighted", TypeError, "fusion"),
        (
            {
                "method": "logit_average",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            },
            ValueError,
            "method",
        ),
        (
            {
                "method": "weighted_probability",
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            },
            ValueError,
            "laya_weight",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": True,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            },
            TypeError,
            "laya_weight",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": "0.9",
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            },
            TypeError,
            "laya_weight",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 1.5,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            },
            ValueError,
            "laya_weight",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": -0.1,
                "baseline_model": "b.joblib",
            },
            ValueError,
            "baseline_weight",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.0,
                "baseline_weight": 0.0,
                "baseline_model": "b.joblib",
            },
            ValueError,
            "之和",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
            },
            ValueError,
            "baseline_model",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "  ",
            },
            ValueError,
            "baseline_model",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": 123,
            },
            ValueError,
            "baseline_model",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": 0,
            },
            ValueError,
            "temperature",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": -1.0,
            },
            ValueError,
            "temperature",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": float("nan"),
            },
            ValueError,
            "temperature",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": "0.8",
            },
            TypeError,
            "temperature",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temperature": True,
            },
            TypeError,
            "temperature",
        ),
        (
            {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
                "temprature": 0.8,
            },
            ValueError,
            "未知键",
        ),
    ],
)
def test_validate_fusion_config_rejects_invalid(fusion, exc, match):
    with pytest.raises(exc, match=match):
        validate_fusion_config({"fusion": fusion})


# ---------------------------------------------------------------- 路径与加载


def test_resolve_baseline_path_relative_to_repo_root(tmp_path):
    rel = "artifacts/final/baseline/baseline_tfidf_logreg.joblib"
    out = resolve_baseline_path(rel, tmp_path)
    assert out == tmp_path / rel
    default = resolve_baseline_path(rel)
    assert default == DEFAULT_REPO_ROOT / rel
    absolute = tmp_path / "x.joblib"
    assert resolve_baseline_path(str(absolute), tmp_path) == absolute


def test_load_fusion_baseline_roundtrip_and_missing(tmp_path):
    pipe, path = make_tiny_pipeline(tmp_path)
    config = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model=str(path),
    )
    loaded = load_fusion_baseline(config)
    texts = ["房间干净", "太差了"]
    np.testing.assert_allclose(
        baseline.predict_proba_positive(loaded, texts),
        baseline.predict_proba_positive(pipe, texts),
        rtol=1e-9,
    )
    missing = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model=str(tmp_path / "nope.joblib"),
    )
    with pytest.raises(FileNotFoundError, match="baseline_model"):
        load_fusion_baseline(missing)


def test_load_fused_baseline_none_without_fusion():
    assert load_fused_baseline({}) is None


def test_fusion_metadata_records_weights_and_temperature():
    assert fusion_metadata(None) is None
    cfg = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="b.joblib",
        temperature=FUSION_TEMPERATURE,
    )
    assert fusion_metadata(cfg) == {
        "method": "weighted_probability",
        "laya_weight": 0.9,
        "baseline_weight": 0.1,
        "baseline_model": "b.joblib",
        "temperature": FUSION_TEMPERATURE,
        "confidence_threshold": None,
        "calibration_method": None,
        "calibration_model": None,
        "calibration_scope": None,
    }


# ---------------------------------------------------------------- 融合数学


def test_fuse_probs_weighted_probability_without_temperature():
    fusion = make_fusion()
    laya = np.array([[0.8, 0.2], [0.4, 0.6]])
    base = np.array([0.3, 0.7])
    out = fuse_probs(laya, base, fusion.config)
    np.testing.assert_allclose(
        out[:, 0], [0.9 * 0.8 + 0.1 * 0.3, 0.9 * 0.4 + 0.1 * 0.7]
    )
    np.testing.assert_allclose(out[:, 1], 1.0 - out[:, 0])
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, rtol=1e-12)


def test_fuse_probs_with_temperature_matches_log_probability_reference():
    """温度校准必须作用在 log 概率上（apply_temperature 期望 logits）。"""
    fusion = make_fusion(temperature=FUSION_TEMPERATURE)
    laya = np.array([[0.8, 0.2]])
    base = np.array([0.3])
    out = fuse_probs(laya, base, fusion.config)
    p = 0.9 * 0.8 + 0.1 * 0.3
    expected = ref_fused_with_temperature(p, FUSION_TEMPERATURE)
    np.testing.assert_allclose(out, expected, rtol=1e-12)
    # 回归：直接把概率当 logits 会得到 softmax(p/T)≈0.647，压向 0.5；
    # 正确的 log 概率温度缩放在 T<1 时必须提高置信度
    wrong = apply_temperature(np.array([[p, 1.0 - p]]), FUSION_TEMPERATURE)
    assert out[0, 0] > p > wrong[0, 0]


def test_fuse_probs_temperature_below_one_never_decreases_confidence():
    """回归：T<1 时校准后置信度（max 概率）不得下降，且方向保持。"""
    fusion = make_fusion(temperature=0.8636069093656575)
    laya = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.55, 0.45]])
    base = np.array([0.8, 0.1, 0.7, 0.4])
    out = fuse_probs(laya, base, fusion.config)
    fused_pos = 0.9 * laya[:, 0] + 0.1 * base
    conf_before = np.maximum(fused_pos, 1.0 - fused_pos)
    conf_after = out.max(axis=-1)
    assert np.all(conf_after >= conf_before - 1e-12)
    assert np.all(conf_after > conf_before)  # 非 0.5 样本严格更自信
    # 方向不变：p>0.5 校准后仍 >0.5，p<0.5 仍 <0.5
    np.testing.assert_array_equal(out[:, 0] > 0.5, fused_pos > 0.5)
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, rtol=1e-12)


def test_fuse_probs_rejects_bad_shapes_and_ranges():
    fusion = make_fusion()
    with pytest.raises(ValueError, match="形状"):
        fuse_probs(np.zeros(2), np.array([0.5]), fusion.config)
    with pytest.raises(ValueError, match="长度"):
        fuse_probs(np.zeros((2, 2)), np.array([0.5]), fusion.config)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fuse_probs(np.zeros((1, 2)), np.array([1.5]), fusion.config)


# ---------------------------------------------------------------- confidence_fallback


def cf_config_dict(threshold=0.9, **extra):
    fusion = {
        "method": "confidence_fallback",
        "laya_weight": 0.9,
        "baseline_weight": 0.1,
        "baseline_model": "b.joblib",
        "confidence_threshold": threshold,
    }
    fusion.update(extra)
    return {"fusion": fusion}


def test_validate_confidence_fallback_valid():
    cfg = validate_fusion_config(cf_config_dict(0.9))
    assert cfg is not None
    assert cfg.method == "confidence_fallback"
    assert cfg.confidence_threshold == pytest.approx(0.9, rel=1e-12)
    # 权重字段保留（metadata/兼容），即使计算不依赖
    assert cfg.laya_weight == 0.9 and cfg.baseline_weight == 0.1


@pytest.mark.parametrize(
    "threshold, exc",
    [
        (None, ValueError),  # 缺失
        (0, ValueError),
        (1, ValueError),
        (-0.1, ValueError),
        (1.5, ValueError),
        (float("nan"), ValueError),
        ("0.9", TypeError),
        (True, TypeError),
    ],
)
def test_validate_confidence_fallback_rejects_bad_threshold(threshold, exc):
    raw = cf_config_dict()["fusion"]
    if threshold is None:
        del raw["confidence_threshold"]
    else:
        raw["confidence_threshold"] = threshold
    with pytest.raises(exc, match="confidence_threshold"):
        validate_fusion_config({"fusion": raw})


def test_validate_weighted_probability_rejects_confidence_threshold():
    """weighted_probability 不接受 confidence_threshold（行为与扩展前一致）。"""
    with pytest.raises(ValueError, match="confidence_threshold"):
        validate_fusion_config(
            {
                "fusion": {
                    "method": "weighted_probability",
                    "laya_weight": 0.9,
                    "baseline_weight": 0.1,
                    "baseline_model": "b.joblib",
                    "confidence_threshold": 0.9,
                }
            }
        )


def test_fuse_probs_confidence_fallback_above_below_and_at_threshold():
    """阈值上走 Laya、阈值下走 baseline、恰好等于阈值走 Laya。"""
    fusion = make_fusion(method="confidence_fallback", confidence_threshold=0.9)
    laya = np.array(
        [
            [0.95, 0.05],  # conf 0.95 >= 0.9 → Laya
            [0.6, 0.4],  # conf 0.6 < 0.9 → baseline
            [0.9, 0.1],  # conf 恰等于阈值 → 不严格小于 → Laya
            [0.2, 0.8],  # conf 0.8 < 0.9 → baseline（负向高置信也回退）
        ]
    )
    base = np.array([0.3, 0.3, 0.3, 0.3])
    out = fuse_probs(laya, base, fusion.config)
    np.testing.assert_allclose(out[:, 0], [0.95, 0.3, 0.9, 0.3], rtol=1e-12)
    np.testing.assert_allclose(out[:, 1], 1.0 - out[:, 0])
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, rtol=1e-12)


def test_fuse_probs_confidence_fallback_ignores_weights():
    """confidence_fallback 计算不依赖权重：不同权重结果完全一致。"""
    laya = np.array([[0.95, 0.05], [0.6, 0.4]])
    base = np.array([0.3, 0.3])
    a = fuse_probs(
        laya,
        base,
        make_fusion(
            method="confidence_fallback",
            confidence_threshold=0.9,
            laya_weight=0.9,
            baseline_weight=0.1,
        ).config,
    )
    b = fuse_probs(
        laya,
        base,
        make_fusion(
            method="confidence_fallback",
            confidence_threshold=0.9,
            laya_weight=0.2,
            baseline_weight=0.8,
        ).config,
    )
    np.testing.assert_array_equal(a, b)


def test_fuse_probs_confidence_fallback_with_temperature_uses_log_probs():
    """confidence_fallback 含 temperature 时沿用 log 概率温度缩放。"""
    fusion = make_fusion(
        method="confidence_fallback",
        confidence_threshold=0.9,
        temperature=FUSION_TEMPERATURE,
    )
    laya = np.array([[0.95, 0.05], [0.6, 0.4]])
    base = np.array([0.3, 0.3])
    out = fuse_probs(laya, base, fusion.config)
    np.testing.assert_allclose(
        out[0], ref_fused_with_temperature(0.95, FUSION_TEMPERATURE)[0], rtol=1e-12
    )
    np.testing.assert_allclose(
        out[1], ref_fused_with_temperature(0.3, FUSION_TEMPERATURE)[0], rtol=1e-12
    )
    # T<1：被选中的概率置信度不得下降
    assert out[0, 0] > 0.95 and out[1, 0] < 0.3


def test_predict_with_fallback_timed_confidence_fallback_mixed_input():
    """predict 路径：空评论 confidence=0.5 自然回退 baseline，耗时含 baseline。"""
    agent = FakeAgent()
    stub = StubBaseline(prob=0.3)
    fusion = make_fusion(
        pipeline=stub, method="confidence_fallback", confidence_threshold=0.9
    )
    reviews = ["好", "", "差"]
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent, reviews, TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, fusion=fusion
    )
    assert mask.tolist() == [False, True, False]
    assert agent.model.calls == 2  # 空行不送模型
    # 假模型 conf=P_HIGH≈0.9975 ≥ 0.9 → 非空行采用 Laya 原概率（非加权）
    np.testing.assert_allclose(probs[[0, 2], 0], [P_HIGH, P_HIGH], rtol=1e-9)
    # 空行回退：Laya 0.5 的 confidence=0.5 < 0.9 → 采用 baseline 概率
    assert probs[1, 0] == pytest.approx(0.3, rel=1e-12)
    assert latencies[1] == 0.0
    assert all(ms > 0 for ms in latencies[[0, 2]])
    np.testing.assert_array_equal(preds, [1, 0, 1])


def test_predict_confidence_fallback_default_weighted_unchanged():
    """同输入下 weighted_probability 结果与扩展前口径一致（加权，非回退）。"""
    agent = FakeAgent()
    fusion = make_fusion()  # weighted, 0.9/0.1
    probs, _, _, _ = predict_with_fallback_timed(
        agent, ["好"], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, fusion=fusion
    )
    np.testing.assert_allclose(probs[0, 0], W_LAYA * P_HIGH + W_BASE * 0.3, rtol=1e-9)


def test_evaluate_split_confidence_fallback_metadata_and_fallback(tmp_path):
    pipe, model_path = make_tiny_pipeline(tmp_path)
    agent = FakeAgent()
    split_csv = tmp_path / "split_cf.csv"
    pd.DataFrame(
        [("s1", "房间不错", 1), ("s2", "", 0)],
        columns=["id", "review", "label"],
    ).to_csv(split_csv, index=False, encoding="utf-8")
    cfg = fusion_run_config(model_path)
    cfg["fusion"]["method"] = "confidence_fallback"
    cfg["fusion"]["confidence_threshold"] = 0.9
    metrics = evaluate_split(
        agent,
        cfg,
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out_cf",
        "validation",
    )
    meta = metrics["metadata"]
    assert meta["fusion"]["method"] == "confidence_fallback"
    assert meta["fusion"]["confidence_threshold"] == pytest.approx(0.9, rel=1e-12)
    assert meta["fusion"]["laya_weight"] == W_LAYA  # 权重仍记录
    pred = pd.read_csv(tmp_path / "out_cf" / "validation_predictions.csv").set_index(
        "id"
    )
    # 非空行 conf≈0.9975 ≥ 0.9 → Laya 原概率
    assert pred.loc["s1", "prob_positive"] == pytest.approx(round(P_HIGH, 6), abs=1e-9)
    assert pred.loc["s1", "latency_ms"] > 0
    # 空行 confidence=0.5 < 0.9 → baseline 概率
    base_empty = float(baseline.predict_proba_positive(pipe, [""])[0])
    assert pred.loc["s2", "prob_positive"] == pytest.approx(
        round(base_empty, 6), abs=1e-9
    )
    assert pred.loc["s2", "latency_ms"] == 0.0


def test_evaluate_split_confidence_fallback_rejects_missing_threshold(tmp_path):
    _, model_path = make_tiny_pipeline(tmp_path)
    agent = FakeAgent()
    split_csv = tmp_path / "split_cf_bad.csv"
    pd.DataFrame([("s1", "好", 1)], columns=["id", "review", "label"]).to_csv(
        split_csv, index=False, encoding="utf-8"
    )
    cfg = fusion_run_config(model_path)
    cfg["fusion"]["method"] = "confidence_fallback"  # 未给 confidence_threshold
    with pytest.raises(ValueError, match="confidence_threshold"):
        evaluate_split(
            agent,
            cfg,
            TEMPERATURE,
            0.5,
            split_csv,
            tmp_path / "out_cf_bad",
            "validation",
        )


# ---------------------------------------------------------------- predict 路径


def test_predict_with_fallback_timed_fusion_blends_and_counts_baseline_calls():
    agent = FakeAgent()
    stub = StubBaseline(prob=0.3)
    fusion = make_fusion(pipeline=stub)
    reviews = ["好", "", "差"]
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent, reviews, TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, fusion=fusion
    )
    assert mask.tolist() == [False, True, False]
    assert agent.model.calls == 2  # 空行不送模型
    # baseline 调用顺序：逐条非空（batch=1）→ 空行回退组
    assert [c for call in stub.calls for c in call] == ["好", "差", ""]
    expected_nonempty = W_LAYA * P_HIGH + W_BASE * 0.3
    expected_fallback = W_LAYA * 0.5 + W_BASE * 0.3
    np.testing.assert_allclose(
        probs[[0, 2], 0], [expected_nonempty, expected_nonempty], rtol=1e-9
    )
    assert probs[1, 0] == pytest.approx(expected_fallback, rel=1e-12)
    assert latencies[1] == 0.0  # 回退行不计时
    assert all(ms > 0 for ms in latencies[[0, 2]])  # 耗时包含 Laya 与 baseline
    np.testing.assert_array_equal(preds, [1, 0, 1])  # 回退融合 0.48 < 0.5 判 0


def test_predict_with_fallback_timed_fusion_with_temperature():
    agent = FakeAgent()
    fusion = make_fusion(temperature=FUSION_TEMPERATURE)
    probs, _, _, _ = predict_with_fallback_timed(
        agent, ["好"], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, fusion=fusion
    )
    p = W_LAYA * P_HIGH + W_BASE * 0.3
    expected = ref_fused_with_temperature(p, FUSION_TEMPERATURE)
    np.testing.assert_allclose(probs[0], expected[0], rtol=1e-12)
    assert probs[0, 0] > p  # T<1：log 概率温度缩放提高置信度


def test_predict_with_fallback_timed_fusion_batch_size_2():
    agent = FakeAgent()
    stub = StubBaseline(prob=0.3)
    fusion = make_fusion(pipeline=stub)
    probs, _, _, latencies = predict_with_fallback_timed(
        agent,
        ["好", "差"],
        TEMPERATURE,
        HEAD_MAX_LEN,
        MAX_LEN,
        batch_size=2,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        fusion=fusion,
    )
    assert agent.model.batch_sizes == [2, 2]  # 双顺序保持两批前向
    assert stub.calls == [["好", "差"]]  # baseline 按批调用且在计时段内
    expected = W_LAYA * P_AVG + W_BASE * 0.3
    np.testing.assert_allclose(probs[:, 0], [expected, expected], rtol=1e-9)
    assert latencies[0] == latencies[1] > 0


def test_predict_without_fusion_keeps_default_behavior():
    agent = FakeAgent()
    probs, _, mask, _ = predict_with_fallback_timed(
        agent, ["好", ""], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN
    )
    assert mask.tolist() == [False, True]
    np.testing.assert_allclose(probs[0, 0], P_HIGH, rtol=1e-9)
    assert probs[1].tolist() == [0.5, 0.5]  # 无 fusion 回退恒 0.5


# ---------------------------------------------------------------- evaluate 路径


def test_evaluate_rows_with_fusion_blends_baseline_probability():
    agent = FakeAgent()
    stub = StubBaseline(prob=0.3)
    fusion = make_fusion(pipeline=stub)
    probs, latencies = evaluate_rows(
        agent, ["好", "差"], [1, 0], TEMPERATURE, MAX_LEN, HEAD_MAX_LEN, fusion=fusion
    )
    assert agent.model.calls == 2
    expected = W_LAYA * P_HIGH + W_BASE * 0.3
    np.testing.assert_allclose(probs, [expected, expected], rtol=1e-9)
    assert stub.calls == [["好"], ["差"]]  # 逐条调用，在逐条计时段内
    assert all(ms > 0 for ms in latencies)


def test_evaluate_split_with_fusion_records_metadata_and_fuses_fallback(tmp_path):
    pipe, model_path = make_tiny_pipeline(tmp_path)
    agent = FakeAgent()
    split_csv = tmp_path / "split.csv"
    pd.DataFrame(
        [("s1", "房间不错", 1), ("s2", "", 0), ("s3", "太差", 0)],
        columns=["id", "review", "label"],
    ).to_csv(split_csv, index=False, encoding="utf-8")
    metrics = evaluate_split(
        agent,
        fusion_run_config(model_path),
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out",
        "validation",
    )
    meta = metrics["metadata"]
    assert meta["fusion"] == {
        "method": "weighted_probability",
        "laya_weight": W_LAYA,
        "baseline_weight": W_BASE,
        "baseline_model": str(model_path),
        "temperature": None,
        "confidence_threshold": None,
        "calibration_method": None,
        "calibration_model": None,
        "calibration_scope": None,
    }
    assert "baseline" in meta["latency_scope"]
    pred = pd.read_csv(tmp_path / "out" / "validation_predictions.csv").set_index("id")
    base_empty = float(baseline.predict_proba_positive(pipe, [""])[0])
    expected_fallback = W_LAYA * 0.5 + W_BASE * base_empty
    row = pred.loc["s2"]
    assert row["prob_positive"] == pytest.approx(round(expected_fallback, 6), abs=1e-9)
    assert row["latency_ms"] == 0.0
    base_s1 = float(baseline.predict_proba_positive(pipe, ["房间不错"])[0])
    expected_s1 = W_LAYA * P_HIGH + W_BASE * base_s1
    assert pred.loc["s1", "prob_positive"] == pytest.approx(
        round(expected_s1, 6), abs=1e-9
    )
    assert pred.loc["s1", "latency_ms"] > 0


def test_evaluate_split_with_fusion_temperature_calibrates_fallback(tmp_path):
    pipe, model_path = make_tiny_pipeline(tmp_path)
    agent = FakeAgent()
    split_csv = tmp_path / "split_t.csv"
    pd.DataFrame([("s1", "", 0)], columns=["id", "review", "label"]).to_csv(
        split_csv, index=False, encoding="utf-8"
    )
    metrics = evaluate_split(
        agent,
        fusion_run_config(model_path, temperature=FUSION_TEMPERATURE),
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out_t",
        "validation",
    )
    assert metrics["metadata"]["fusion"]["temperature"] == pytest.approx(
        FUSION_TEMPERATURE, rel=1e-12
    )
    base_empty = float(baseline.predict_proba_positive(pipe, [""])[0])
    p = W_LAYA * 0.5 + W_BASE * base_empty
    expected = ref_fused_with_temperature(p, FUSION_TEMPERATURE)[0, 0]
    pred = pd.read_csv(tmp_path / "out_t" / "validation_predictions.csv")
    assert pred.loc[0, "prob_positive"] == pytest.approx(
        round(float(expected), 6), abs=1e-9
    )


def test_evaluate_split_without_fusion_metadata_none_and_fallback_half(tmp_path):
    agent = FakeAgent()
    split_csv = tmp_path / "split_plain.csv"
    pd.DataFrame([("s1", "", 0)], columns=["id", "review", "label"]).to_csv(
        split_csv, index=False, encoding="utf-8"
    )
    metrics = evaluate_split(
        agent,
        {
            "model_id": "fake-model",
            "revision": "0" * 40,
            "max_len": MAX_LEN,
            "head_max_len": HEAD_MAX_LEN,
        },
        TEMPERATURE,
        0.5,
        split_csv,
        tmp_path / "out_plain",
        "validation",
    )
    assert metrics["metadata"]["fusion"] is None
    pred = pd.read_csv(tmp_path / "out_plain" / "validation_predictions.csv")
    assert pred.loc[0, "prob_positive"] == 0.5
    assert agent.model.calls == 0  # 空行不送模型


def test_evaluate_split_rejects_invalid_fusion_config(tmp_path):
    agent = FakeAgent()
    split_csv = tmp_path / "split_bad.csv"
    pd.DataFrame([("s1", "好", 1)], columns=["id", "review", "label"]).to_csv(
        split_csv, index=False, encoding="utf-8"
    )
    cfg = fusion_run_config(tmp_path / "unused.joblib")
    cfg["fusion"]["method"] = "logit_average"
    with pytest.raises(ValueError, match="method"):
        evaluate_split(
            agent, cfg, TEMPERATURE, 0.5, split_csv, tmp_path / "out_bad", "validation"
        )


def test_saved_pipeline_loads_via_joblib(tmp_path):
    """确认融合加载的就是 joblib 保存的同一 sklearn Pipeline。"""
    pipe, path = make_tiny_pipeline(tmp_path)
    loaded = joblib.load(path)
    texts = ["干净", "差"]
    np.testing.assert_allclose(
        baseline.predict_proba_positive(loaded, texts),
        baseline.predict_proba_positive(pipe, texts),
        rtol=1e-12,
    )


# ---------------------------------------------------------------- isotonic 校准


class StubCalibrator:
    """假校准器：predict 返回固定值并记录输入（接口与 IsotonicRegression 一致）。"""

    def __init__(self, out: float = 0.42):
        self.out = float(out)
        self.calls: list[np.ndarray] = []

    def predict(self, p):
        p = np.asarray(p, dtype=np.float64)
        self.calls.append(p.copy())
        return np.full(p.shape, self.out)


def make_isotonic(tmp_path, name="isotonic.joblib"):
    """用小数据拟合并保存一个真实 isotonic 校准器，返回 (model, 绝对路径)。"""
    from hotel_sentiment.calibration import fit_isotonic, save_isotonic

    model = fit_isotonic([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1])
    path = save_isotonic(model, tmp_path / name)
    return model, path


def calibration_fusion_config(base_path, calib_path, **extra):
    fusion = {
        "method": "weighted_probability",
        "laya_weight": W_LAYA,
        "baseline_weight": W_BASE,
        "baseline_model": str(base_path),
        "calibration_method": "isotonic",
        "calibration_model": str(calib_path),
    }
    fusion.update(extra)
    return {"fusion": fusion}


def test_validate_calibration_config_valid_and_invalid():
    cfg = validate_fusion_config(calibration_fusion_config("b.joblib", "iso.joblib"))
    assert cfg is not None
    assert cfg.calibration_method == "isotonic"
    assert cfg.calibration_model == "iso.joblib"
    # 缺省无校准字段 → None（行为不变）
    plain = validate_fusion_config(
        {
            "fusion": {
                "method": "weighted_probability",
                "laya_weight": 0.9,
                "baseline_weight": 0.1,
                "baseline_model": "b.joblib",
            }
        }
    )
    assert plain is not None
    assert plain.calibration_method is None and plain.calibration_model is None


@pytest.mark.parametrize(
    "mutation, exc, match",
    [
        (
            {"calibration_method": "sigmoid", "calibration_model": "iso.joblib"},
            ValueError,
            "calibration_method",
        ),
        ({"calibration_method": "isotonic"}, ValueError, "calibration_model"),
        (
            {"calibration_method": "isotonic", "calibration_model": "  "},
            ValueError,
            "calibration_model",
        ),
        (
            {"calibration_method": "isotonic", "calibration_model": 123},
            ValueError,
            "calibration_model",
        ),
        ({"calibration_model": "iso.joblib"}, ValueError, "calibration_method"),
    ],
)
def test_validate_calibration_config_rejects_invalid(mutation, exc, match):
    fusion = {
        "method": "weighted_probability",
        "laya_weight": 0.9,
        "baseline_weight": 0.1,
        "baseline_model": "b.joblib",
    }
    fusion.update(mutation)
    with pytest.raises(exc, match=match):
        validate_fusion_config({"fusion": fusion})


def test_load_fused_baseline_loads_calibrator_and_validates_path(tmp_path):
    from hotel_sentiment.calibration import apply_isotonic

    _, base_path = make_tiny_pipeline(tmp_path)
    model, iso_path = make_isotonic(tmp_path)
    fused = load_fused_baseline(
        calibration_fusion_config(base_path, iso_path), tmp_path
    )
    assert fused is not None and fused.calibrator is not None
    np.testing.assert_allclose(
        apply_isotonic(fused.calibrator, [0.3, 0.7]),
        apply_isotonic(model, [0.3, 0.7]),
        rtol=1e-12,
    )
    with pytest.raises(FileNotFoundError, match="calibration_model"):
        load_fused_baseline(
            calibration_fusion_config(base_path, tmp_path / "nope.joblib"), tmp_path
        )


def test_fuse_probs_applies_calibrator_after_fusion():
    """isotonic 在融合输出之后应用；空回退（0.5）走同一路径。"""
    fusion = make_fusion()
    laya = np.array([[0.8, 0.2]])
    base = np.array([0.3])
    raw = fuse_probs(laya, base, fusion.config)
    model = StubCalibrator(out=0.42)
    out = fuse_probs(laya, base, fusion.config, calibrator=model)
    np.testing.assert_allclose(out, [[0.42, 0.58]], rtol=1e-12)
    np.testing.assert_allclose(
        model.calls[0], raw[:, 0], rtol=1e-12
    )  # 校准作用于融合结果
    # 不传 calibrator 与旧行为逐位一致
    np.testing.assert_array_equal(
        raw, fuse_probs(laya, base, fusion.config, calibrator=None)
    )


def test_fuse_probs_calibrator_applies_after_temperature():
    """temperature 与 isotonic 同时存在：先 log 温度缩放，再 isotonic。"""
    fusion = make_fusion(temperature=FUSION_TEMPERATURE)
    laya = np.array([[0.8, 0.2]])
    base = np.array([0.3])
    tempered = fuse_probs(laya, base, fusion.config)
    model = StubCalibrator(out=0.42)
    out = fuse_probs(laya, base, fusion.config, calibrator=model)
    np.testing.assert_allclose(model.calls[0], tempered[:, 0], rtol=1e-12)
    np.testing.assert_allclose(out, [[0.42, 0.58]], rtol=1e-12)


def test_predict_with_fallback_timed_calibrates_nonempty_and_fallback():
    """predict 路径：非空与空回退都经校准器，校准调用在计时段内。"""
    agent = FakeAgent()
    stub = StubCalibrator(out=0.42)
    fusion = FusedBaseline(
        config=FusionConfig(
            method="weighted_probability",
            laya_weight=W_LAYA,
            baseline_weight=W_BASE,
            baseline_model="stub.joblib",
            calibration_method="isotonic",
            calibration_model="stub_iso.joblib",
        ),
        pipeline=StubBaseline(prob=0.3),
        calibrator=stub,
    )
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent, ["好", ""], TEMPERATURE, HEAD_MAX_LEN, MAX_LEN, fusion=fusion
    )
    assert mask.tolist() == [False, True]
    assert len(stub.calls) == 2  # 非空批 + 空回退组各一次
    np.testing.assert_allclose(probs[:, 0], [0.42, 0.42], rtol=1e-12)
    assert latencies[1] == 0.0
    assert latencies[0] > 0
    np.testing.assert_array_equal(preds, [0, 0])  # 0.42 < 0.5 判 0


def test_fusion_metadata_records_calibration():
    cfg = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="b.joblib",
        calibration_method="isotonic",
        calibration_model="iso.joblib",
    )
    meta = fusion_metadata(cfg)
    assert meta is not None
    assert meta["calibration_method"] == "isotonic"
    assert meta["calibration_model"] == "iso.joblib"


# ---------------------------------------------------------------- histogram 校准


def make_histogram(tmp_path, name="histogram.joblib"):
    """用小数据拟合并保存一个真实 histogram 校准器，返回 (model, 绝对路径)。"""
    from hotel_sentiment.calibration import HistogramCalibrator, save_isotonic

    model = HistogramCalibrator(n_bins=5, alpha=1.0).fit(
        [0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1]
    )
    path = save_isotonic(model, tmp_path / name)
    return model, path


def test_validate_calibration_config_allows_histogram():
    cfg = validate_fusion_config(
        calibration_fusion_config(
            "b.joblib", "hist.joblib", calibration_method="histogram"
        )
    )
    assert cfg is not None
    assert cfg.calibration_method == "histogram"
    assert cfg.calibration_model == "hist.joblib"


def test_load_fused_baseline_loads_histogram_calibrator(tmp_path):
    from hotel_sentiment.calibration import apply_isotonic

    _, base_path = make_tiny_pipeline(tmp_path)
    model, hist_path = make_histogram(tmp_path)
    fused = load_fused_baseline(
        calibration_fusion_config(base_path, hist_path, calibration_method="histogram"),
        tmp_path,
    )
    assert fused is not None and fused.calibrator is not None
    np.testing.assert_allclose(
        apply_isotonic(fused.calibrator, [0.3, 0.7]),
        apply_isotonic(model, [0.3, 0.7]),
        rtol=1e-12,
    )
    with pytest.raises(FileNotFoundError, match="calibration_model"):
        load_fused_baseline(
            calibration_fusion_config(
                base_path, tmp_path / "nope.joblib", calibration_method="histogram"
            ),
            tmp_path,
        )


def test_fuse_probs_applies_histogram_calibrator_after_fusion(tmp_path):
    """histogram 与 isotonic 同一应用路径：在融合输出之后校准正类概率。"""
    from hotel_sentiment.calibration import apply_isotonic

    fusion = make_fusion()
    laya = np.array([[0.8, 0.2]])
    base = np.array([0.3])
    raw = fuse_probs(laya, base, fusion.config)
    hist, _ = make_histogram(tmp_path)
    out = fuse_probs(laya, base, fusion.config, calibrator=hist)
    expected_pos = apply_isotonic(hist, raw[:, 0])
    np.testing.assert_allclose(out[:, 0], expected_pos, rtol=1e-12)
    np.testing.assert_allclose(out[:, 1], 1.0 - expected_pos, rtol=1e-12)


def test_fusion_metadata_records_histogram_calibration():
    cfg = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="b.joblib",
        calibration_method="histogram",
        calibration_model="hist.joblib",
    )
    meta = fusion_metadata(cfg)
    assert meta is not None
    assert meta["calibration_method"] == "histogram"
    assert meta["calibration_model"] == "hist.joblib"


# ---------------------------------------------------------------- platt 校准


def make_platt(tmp_path, name="platt_fallback.joblib"):
    """用小数据拟合并保存一个真实 Platt 校准器，返回 (model, 绝对路径)。"""
    from hotel_sentiment.calibration import fit_platt, save_isotonic

    model = fit_platt([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1])
    path = save_isotonic(model, tmp_path / name)
    return model, path


def test_validate_calibration_config_allows_platt_scope_defaults_to_all():
    cfg = validate_fusion_config(
        calibration_fusion_config(
            "b.joblib", "platt.joblib", calibration_method="platt"
        )
    )
    assert cfg is not None
    assert cfg.calibration_method == "platt"
    assert cfg.calibration_scope == "all"  # 缺省归一化为 all（旧行为）


def test_validate_calibration_scope_fallback_only():
    cfg = validate_fusion_config(
        {
            "fusion": {
                "method": "confidence_fallback",
                "laya_weight": W_LAYA,
                "baseline_weight": W_BASE,
                "baseline_model": "b.joblib",
                "confidence_threshold": 0.9,
                "calibration_method": "platt",
                "calibration_model": "platt.joblib",
                "calibration_scope": "fallback_only",
            }
        }
    )
    assert cfg is not None
    assert cfg.method == "confidence_fallback"
    assert cfg.calibration_method == "platt"
    assert cfg.calibration_scope == "fallback_only"


@pytest.mark.parametrize(
    "mutation, match",
    [
        ({"calibration_scope": "rows"}, "calibration_scope"),  # 非法值
        ({"calibration_scope": 123}, "calibration_scope"),  # 非字符串
        (
            {
                "method": "weighted_probability",
                "confidence_threshold": None,
                "calibration_scope": "fallback_only",
            },
            "fallback_only",  # 需要 confidence_fallback 定位回退行
        ),
    ],
)
def test_validate_calibration_scope_rejects_invalid(mutation, match):
    fusion = {
        "method": "confidence_fallback",
        "laya_weight": W_LAYA,
        "baseline_weight": W_BASE,
        "baseline_model": "b.joblib",
        "confidence_threshold": 0.9,
        "calibration_method": "platt",
        "calibration_model": "platt.joblib",
    }
    fusion.update(mutation)
    with pytest.raises(ValueError, match=match):
        validate_fusion_config({"fusion": fusion})
    # scope 无 calibration_method → 拒绝
    with pytest.raises(ValueError, match="calibration_scope"):
        validate_fusion_config(
            {
                "fusion": {
                    "method": "confidence_fallback",
                    "laya_weight": W_LAYA,
                    "baseline_weight": W_BASE,
                    "baseline_model": "b.joblib",
                    "confidence_threshold": 0.9,
                    "calibration_scope": "all",
                }
            }
        )


def test_load_fused_baseline_loads_platt_calibrator(tmp_path):
    from hotel_sentiment.calibration import apply_isotonic

    _, base_path = make_tiny_pipeline(tmp_path)
    model, platt_path = make_platt(tmp_path)
    fused = load_fused_baseline(
        calibration_fusion_config(base_path, platt_path, calibration_method="platt"),
        tmp_path,
    )
    assert fused is not None and fused.calibrator is not None
    np.testing.assert_allclose(
        apply_isotonic(fused.calibrator, [0.3, 0.7]),
        apply_isotonic(model, [0.3, 0.7]),
        rtol=1e-12,
    )
    with pytest.raises(FileNotFoundError, match="calibration_model"):
        load_fused_baseline(
            calibration_fusion_config(
                base_path, tmp_path / "nope.joblib", calibration_method="platt"
            ),
            tmp_path,
        )


def test_fuse_probs_fallback_only_calibrates_only_fallback_rows():
    """scope='fallback_only'：仅 conf<threshold 行被校准，其余行保持 Laya 概率。"""
    from hotel_sentiment.calibration import fit_isotonic

    config = FusionConfig(
        method="confidence_fallback",
        laya_weight=W_LAYA,
        baseline_weight=W_BASE,
        baseline_model="stub.joblib",
        confidence_threshold=0.9,
        calibration_method="platt",
        calibration_model="platt.joblib",
        calibration_scope="fallback_only",
    )
    # 行0 conf=0.95（高置信）、行1 conf=0.9（边界，不回退）、行2 conf=0.5（回退）
    laya = np.array([[0.95, 0.05], [0.9, 0.1], [0.5, 0.5]])
    base = np.array([0.3, 0.3, 0.7])
    raw = fuse_probs(laya, base, config)
    np.testing.assert_allclose(raw[:, 0], [0.95, 0.9, 0.7], rtol=1e-12)

    iso = fit_isotonic([0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1])
    out = fuse_probs(laya, base, config, calibrator=iso)
    from hotel_sentiment.calibration import apply_isotonic

    calibrated_pos = apply_isotonic(iso, np.array([0.7]))
    assert out[0, 0] == pytest.approx(0.95)  # 高置信行保持 Laya 原概率
    assert out[1, 0] == pytest.approx(0.9)  # 边界行（conf==threshold）保持
    assert out[2, 0] == pytest.approx(calibrated_pos[0])  # 仅回退行被校准
    np.testing.assert_allclose(out[:, 1], 1.0 - out[:, 0], rtol=1e-12)

    # scope 缺省（None → all）与显式 'all'：全部行校准（旧行为不变）
    config_none = FusionConfig(
        method="confidence_fallback",
        laya_weight=W_LAYA,
        baseline_weight=W_BASE,
        baseline_model="stub.joblib",
        confidence_threshold=0.9,
        calibration_method="platt",
        calibration_model="platt.joblib",
    )
    config_all = FusionConfig(
        method="confidence_fallback",
        laya_weight=W_LAYA,
        baseline_weight=W_BASE,
        baseline_model="stub.joblib",
        confidence_threshold=0.9,
        calibration_method="platt",
        calibration_model="platt.joblib",
        calibration_scope="all",
    )
    out_none = fuse_probs(laya, base, config_none, calibrator=iso)
    out_all = fuse_probs(laya, base, config_all, calibrator=iso)
    np.testing.assert_array_equal(out_none, out_all)
    np.testing.assert_allclose(
        out_all[:, 0], apply_isotonic(iso, raw[:, 0]), rtol=1e-12
    )
    assert out_all[0, 0] != pytest.approx(0.95)  # all 模式高置信行也被校准
    # 校准器为 None 时 scope 不影响输出（无校准旧行为）
    np.testing.assert_array_equal(
        fuse_probs(laya, base, config), fuse_probs(laya, base, config_none)
    )


def test_fusion_metadata_records_calibration_scope():
    cfg = FusionConfig(
        method="confidence_fallback",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="b.joblib",
        confidence_threshold=0.9,
        calibration_method="platt",
        calibration_model="platt.joblib",
        calibration_scope="fallback_only",
    )
    meta = fusion_metadata(cfg)
    assert meta is not None
    assert meta["calibration_method"] == "platt"
    assert meta["calibration_scope"] == "fallback_only"


# ---------------------------------------------------------------- direction_isotonic 校准


def make_direction(tmp_path, name="direction_isotonic.joblib"):
    """用小数据拟合并保存一个真实保方向校准器，返回 (model, 绝对路径)。"""
    from hotel_sentiment.calibration import (
        DirectionPreservingCalibrator,
        save_isotonic,
    )

    model = DirectionPreservingCalibrator().fit(
        [0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1]
    )
    path = save_isotonic(model, tmp_path / name)
    return model, path


def test_validate_calibration_config_allows_direction_isotonic():
    cfg = validate_fusion_config(
        calibration_fusion_config(
            "b.joblib", "dir.joblib", calibration_method="direction_isotonic"
        )
    )
    assert cfg is not None
    assert cfg.calibration_method == "direction_isotonic"
    assert cfg.calibration_scope == "all"  # 缺省归一化


def test_load_fused_baseline_loads_direction_calibrator(tmp_path):
    from hotel_sentiment.calibration import apply_isotonic

    _, base_path = make_tiny_pipeline(tmp_path)
    model, dir_path = make_direction(tmp_path)
    fused = load_fused_baseline(
        calibration_fusion_config(
            base_path, dir_path, calibration_method="direction_isotonic"
        ),
        tmp_path,
    )
    assert fused is not None and fused.calibrator is not None
    np.testing.assert_allclose(
        apply_isotonic(fused.calibrator, [0.3, 0.7]),
        apply_isotonic(model, [0.3, 0.7]),
        rtol=1e-12,
    )


def test_fuse_probs_direction_calibrator_preserves_fused_labels(tmp_path):
    """保方向校准器在融合/回退概率生成后应用：融合标签逐位不变。"""
    from hotel_sentiment.calibration import (
        DirectionPreservingCalibrator,
        apply_isotonic,
    )

    fusion = make_fusion()
    laya = np.array([[0.95, 0.05], [0.6, 0.4], [0.3, 0.7], [0.05, 0.95]])
    base = np.array([0.2, 0.4, 0.8, 0.9])
    raw = fuse_probs(laya, base, fusion.config)
    model = DirectionPreservingCalibrator().fit(
        [0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1]
    )
    out = fuse_probs(laya, base, fusion.config, calibrator=model)
    np.testing.assert_array_equal(out[:, 0] >= 0.5, raw[:, 0] >= 0.5)
    np.testing.assert_allclose(out[:, 0], apply_isotonic(model, raw[:, 0]), rtol=1e-12)
    np.testing.assert_allclose(out[:, 1], 1.0 - out[:, 0], rtol=1e-12)
    # 校准确实改变了置信度（非恒等映射），但类别不变
    assert not np.array_equal(out[:, 0], raw[:, 0])


def test_fuse_probs_direction_calibrator_fallback_only_preserves_fallback_labels():
    """fallback_only + 保方向校准：回退行类别不变，非回退行保持 Laya 概率。"""
    from hotel_sentiment.calibration import DirectionPreservingCalibrator

    config = FusionConfig(
        method="confidence_fallback",
        laya_weight=W_LAYA,
        baseline_weight=W_BASE,
        baseline_model="stub.joblib",
        confidence_threshold=0.9,
        calibration_method="direction_isotonic",
        calibration_model="dir.joblib",
        calibration_scope="fallback_only",
    )
    laya = np.array([[0.95, 0.05], [0.5, 0.5], [0.2, 0.8]])
    base = np.array([0.3, 0.7, 0.9])
    raw = fuse_probs(laya, base, config)
    model = DirectionPreservingCalibrator().fit(
        [0.1, 0.2, 0.4, 0.6, 0.8, 0.9], [0, 0, 0, 1, 1, 1]
    )
    out = fuse_probs(laya, base, config, calibrator=model)
    assert out[0, 0] == pytest.approx(0.95)  # 非回退行保持 Laya 原概率
    np.testing.assert_array_equal(out[:, 0] >= 0.5, raw[:, 0] >= 0.5)


def test_fusion_metadata_records_direction_calibration():
    cfg = FusionConfig(
        method="weighted_probability",
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model="b.joblib",
        calibration_method="direction_isotonic",
        calibration_model="dir.joblib",
    )
    meta = fusion_metadata(cfg)
    assert meta is not None
    assert meta["calibration_method"] == "direction_isotonic"
    assert meta["calibration_model"] == "dir.joblib"
