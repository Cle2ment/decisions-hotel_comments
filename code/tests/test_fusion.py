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
    pipeline=None, temperature=None, laya_weight=W_LAYA, baseline_weight=W_BASE
):
    config = FusionConfig(
        method="weighted_probability",
        laya_weight=laya_weight,
        baseline_weight=baseline_weight,
        baseline_model="stub.joblib",
        temperature=temperature,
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
