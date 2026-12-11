"""路线A CUDA Graph 分桶的单元测试（CPU 假模型，不触 GPU、不联网）。

覆盖（docs/PERFORMANCE_PROTOCOL.md 路线A的工程口径）：
- 桶选择 select_bucket 的纯逻辑与预注册桶/固定 N=2 常量；
- 启动捕获在不支持的环境（CPU）整体回退 eager 并记录 fallback_reason；
- replay 在禁用/未命中（N!=2、max_len 不一致）时返回 None 并记录原因；
- 用 CPU 桩桶验证 replay 主路径：编码→collate→写静态缓冲→replay→clone 输出；
- predict 链路默认兼容：graph_runner=None 与既有 eager 路径逐位一致；
  注入桩 runner 时结果按桩 logits 输出（接线验证）；
- predict_csv 摘要仅在传入 runner 时新增 accel_mode/cuda_graph_status；
- 常驻服务 cuda_graph=True 的启动降级（CPU 上捕获失败不影响就绪）与
  meta/run_meta 记录；默认关闭时不构造 runner、不加计时键。
真实 GPU 的捕获/等值（max|Δp|≤1e-6）/计时对照在 artifacts 验收时单独执行，
不属于本单元测试范围。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from laya.common import collate_items
from laya.train import encode_item

from cuda_graph import (
    CUDA_GRAPH_BATCH_SIZE,
    CUDA_GRAPH_BUCKETS,
    CudaGraphRunner,
    _BucketGraph,
)
from inference_service import InferenceService, PredictRequest
from predict import (
    OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
    predict_csv,
    predict_probs,
    predict_with_fallback_timed,
)
from train import build_items

MAX_LEN = 512
HEAD_MAX_LEN = 256
TEMPERATURE = 1.0

CONTENT_2ROWS = "id,review\nS1,房间干净整洁，前台服务热情\nS2,\n"


# ---------------------------------------------------------------- 假模型组件
# 与 test_option_order_inference 同一形状：字符 id 的假 tokenizer +
# 恒定 logits [3, -3] 的假决策头（槽位 0 = positive）。


class _FakeTokenizer:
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


class _SlotConstantModel:
    """假决策头：恒定 logits，记录前向次数与批大小。"""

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


class _FakeAgent:
    def __init__(self):
        self.model = _SlotConstantModel()
        self.tok = _FakeTokenizer()
        self.device = torch.device("cpu")


def _make_runner() -> CudaGraphRunner:
    """CPU 假组件上的 runner（不捕获）。"""
    return CudaGraphRunner(
        _SlotConstantModel(), _FakeTokenizer(), "cpu", MAX_LEN, HEAD_MAX_LEN
    )


def _encode_two(
    reviews: tuple[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """两条评论经生产编码管线得到的 items 与自然 collate 批次（CPU 张量）。"""
    tok = _FakeTokenizer()
    items, _skipped = build_items(tok, list(reviews), [1, 1], MAX_LEN, HEAD_MAX_LEN)
    batch = collate_items(
        [[encode_item(tok, it, MAX_LEN, HEAD_MAX_LEN) for it in items]],
        tok.pad_token_id,
    )
    return items, batch


def _write_run_dir(tmp_path: Path) -> Path:
    """最小 run 目录：config.json + temperature.json（真实格式）。"""
    run_dir = tmp_path / "final_laya"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"max_len": MAX_LEN, "head_max_len": HEAD_MAX_LEN}),
        encoding="utf-8",
    )
    (run_dir / "temperature.json").write_text(
        json.dumps({"temperature": TEMPERATURE}), encoding="utf-8"
    )
    return run_dir


def _make_fake_loader(holder: dict[str, Any] | None = None):
    def loader(model_dir, run_dir, device=None):
        config = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
        temperature = float(
            json.loads(
                (Path(run_dir) / "temperature.json").read_text(encoding="utf-8")
            )["temperature"]
        )
        agent = _FakeAgent()
        if holder is not None:
            holder["agent"] = agent
            holder["run_config"] = config
        return agent, config, temperature, 0.5

    return loader


def _fake_warmer(agent, run_config, temperature) -> float:
    return 0.0421


# ---------------------------------------------------------------- 常量与桶选择


def test_protocol_constants_fixed() -> None:
    """路线A协议常量：桶列表与固定 N=2 不得漂移。"""
    assert CUDA_GRAPH_BUCKETS == (96, 128, 192, 256, 384, 512)
    assert CUDA_GRAPH_BATCH_SIZE == 2


def test_runner_rejects_unsorted_buckets() -> None:
    with pytest.raises(ValueError, match="升序"):
        CudaGraphRunner(
            _SlotConstantModel(),
            _FakeTokenizer(),
            "cpu",
            MAX_LEN,
            HEAD_MAX_LEN,
            buckets=(128, 96, 192),
        )


def test_select_bucket_picks_smallest_covering() -> None:
    """最小覆盖桶：边界含桶长本身，超出最大桶返回 None（回退 eager）。"""
    runner = _make_runner()
    assert runner.select_bucket(1) == 96
    assert runner.select_bucket(96) == 96
    assert runner.select_bucket(97) == 128
    assert runner.select_bucket(192) == 192
    assert runner.select_bucket(193) == 256
    assert runner.select_bucket(384) == 384
    assert runner.select_bucket(512) == 512
    assert runner.select_bucket(513) is None


# ---------------------------------------------------------------- 启动捕获回退


def test_capture_on_cpu_falls_back_to_eager_with_reason() -> None:
    """CPU（不支持 CUDA Graph）上捕获：整体回退 eager，原因明确，服务可用。"""
    runner = _make_runner()
    runner.capture()
    assert runner.accel_mode == "eager"
    assert runner.enabled is False
    assert runner.fallback_reason is not None
    assert runner.status()["captured_buckets"] == []
    runner.capture()  # 幂等：再次调用不抛出、不改状态
    assert runner.accel_mode == "eager"
    assert runner.capture_sec == 0.0


def test_replay_returns_none_when_disabled() -> None:
    """未启用（捕获回退后）：replay 直接返回 None，调用方走 eager。"""
    runner = _make_runner()
    runner.capture()
    items, _batch = _encode_two(("房间干净", "服务很好"))
    assert runner.replay_logits(items, MAX_LEN, HEAD_MAX_LEN) is None
    assert runner.eager_fallback_batches == 0  # 禁用期不重复计数


# ---------------------------------------------------------------- replay 主路径


class _NoopGraph:
    def replay(self) -> None:  # pragma: no cover - 桩不执行真实图
        pass


def _make_stub_bucket(bucket_len: int) -> _BucketGraph:
    """CPU 桩桶：静态缓冲 + 固定输出；replay() 为空操作。"""
    return _BucketGraph(
        bucket_len=bucket_len,
        marker_width=2,
        graph=_NoopGraph(),
        input_ids=torch.zeros((2, bucket_len), dtype=torch.int64),
        attention_mask=torch.zeros((2, bucket_len), dtype=torch.int64),
        marker_pos=torch.zeros((2, 2), dtype=torch.int64),
        marker_mask=torch.zeros((2, 2), dtype=torch.bool),
        qtype=torch.zeros((2,), dtype=torch.int64),
        logits=torch.tensor([[3.0, -3.0], [-3.0, 3.0]], dtype=torch.float32),
    )


def _enable_with_stub(
    runner: CudaGraphRunner, reviews: tuple[str, str]
) -> tuple[_BucketGraph, int]:
    """把 runner 强制置为 graph 态，并按给定评论的自然长度挂对应桶的 CPU 桩。

    返回 (桩桶, 自然长度)。桩桶缓存于 runner._graphs（多次调用可复用）。
    """
    _items, batch = _encode_two(reviews)
    natural_len = int(batch["input_ids"].shape[1])
    bucket = runner.select_bucket(natural_len)
    assert bucket is not None
    runner.accel_mode = "graph"  # 测试注入：绕过真实 CUDA 捕获
    if bucket not in runner._graphs:
        runner._graphs[bucket] = _make_stub_bucket(bucket)
    return runner._graphs[bucket], natural_len


def test_replay_happy_path_writes_static_buffers_and_clones_output() -> None:
    """replay 主路径：静态缓冲按编码批次覆写，输出为桩 logits 的独立副本。"""
    runner = _make_runner()
    reviews = ("房间干净", "服务很好")
    stub, natural_len = _enable_with_stub(runner, reviews)
    items, batch = _encode_two(reviews)

    first = runner.replay_logits(items, MAX_LEN, HEAD_MAX_LEN)
    assert first is not None
    assert first.shape == (2, 2)
    np.testing.assert_array_equal(first, stub.logits.numpy())
    assert runner.replayed_batches == 1
    # 静态缓冲写入：实际 token 区与 collate 结果一致
    np.testing.assert_array_equal(
        stub.input_ids[:, :natural_len].numpy(), batch["input_ids"].numpy()
    )
    np.testing.assert_array_equal(
        stub.attention_mask[:, :natural_len].numpy(), batch["attention_mask"].numpy()
    )
    np.testing.assert_array_equal(stub.marker_pos.numpy(), batch["marker_pos"].numpy())
    np.testing.assert_array_equal(
        stub.marker_mask.numpy(), batch["marker_mask"].numpy()
    )
    np.testing.assert_array_equal(stub.qtype.numpy(), batch["qtype"].numpy())
    # 输出是 clone：改桩 logits 不影响已返回结果
    stub.logits.fill_(99.0)
    np.testing.assert_array_equal(first, np.array([[3.0, -3.0], [-3.0, 3.0]]))


def test_replay_overwrites_pad_region_for_shorter_followup_batch() -> None:
    """回归：更短的后续批次必须整块重写，pad 区不得残留上一批 token。

    若只覆盖 [:natural_len]，上一批更长的 attention_mask=1 会残留，使下一批
    attend 到无关 token（真实 GPU 上表现为 Δp 远超 1e-6 的静默错误）。
    """
    runner = _make_runner()

    long_reviews = (
        "房间干净整洁，前台服务热情，早餐丰富",
        "设施老旧，卫生很差，不会再入住",
    )
    long_stub, natural_long = _enable_with_stub(runner, long_reviews)
    long_items, _long_batch = _encode_two(long_reviews)
    assert runner.replay_logits(long_items, MAX_LEN, HEAD_MAX_LEN) is not None

    short_reviews = ("好", "差")
    short_stub, natural_short = _enable_with_stub(runner, short_reviews)
    short_items, short_batch = _encode_two(short_reviews)
    assert natural_short < natural_long
    assert runner.replay_logits(short_items, MAX_LEN, HEAD_MAX_LEN) is not None
    stub = short_stub  # 当前批命中的桶
    bucket_len = stub.bucket_len
    # 两批必须命中同一桶，残留检查才有意义（两条评论自然长度都 ≤ 96）
    assert stub is long_stub
    # 整块重写：实际 token 区为当前批，pad 区全为 0（无上一批残留）
    np.testing.assert_array_equal(
        stub.attention_mask[:, :natural_short].numpy(),
        short_batch["attention_mask"].numpy(),
    )
    assert int(stub.attention_mask[:, natural_short:].sum()) == 0
    np.testing.assert_array_equal(
        stub.input_ids[:, :natural_short].numpy(), short_batch["input_ids"].numpy()
    )
    assert int(stub.input_ids[:, natural_short:].ne(0).sum()) == 0
    # 参考口径：整块重写等价于把自然批次填充到桶长
    ref_ids = np.full((2, bucket_len), _FakeTokenizer.pad_token_id, dtype=np.int64)
    ref_ids[:, :natural_short] = short_batch["input_ids"].numpy()
    np.testing.assert_array_equal(stub.input_ids.numpy(), ref_ids)


def test_replay_miss_records_reason_and_counter() -> None:
    """未命中批次：N!=2 与 max_len 不一致 → None + 计数 + 最近原因。"""
    runner = _make_runner()
    reviews = ("房间干净", "服务很好")
    _enable_with_stub(runner, reviews)
    items, _batch = _encode_two(reviews)

    assert runner.replay_logits(items[:1], MAX_LEN, HEAD_MAX_LEN) is None
    assert runner.eager_fallback_batches == 1
    assert runner.last_eager_fallback_reason is not None
    assert "N=1" in runner.last_eager_fallback_reason

    assert runner.replay_logits(items, 256, HEAD_MAX_LEN) is None
    assert runner.eager_fallback_batches == 2
    assert "max_len" in runner.last_eager_fallback_reason

    assert runner.replay_logits(items[:0], MAX_LEN, HEAD_MAX_LEN) is None
    assert runner.eager_fallback_batches == 3


# ---------------------------------------------------------------- predict 默认兼容


def test_predict_without_runner_matches_existing_eager_path() -> None:
    """graph_runner=None（默认）：与既有 eager 入口 predict_probs 逐位一致。"""
    agent = _FakeAgent()
    reviews = ["房间干净整洁，前台服务热情", "位置偏远，设施老旧", "早餐丰富，值得推荐"]
    probs, preds, mask, _lat = predict_with_fallback_timed(
        agent, reviews, TEMPERATURE, head_max_len=HEAD_MAX_LEN, max_len=MAX_LEN
    )
    ref = predict_probs(
        agent, reviews, TEMPERATURE, head_max_len=HEAD_MAX_LEN, max_len=MAX_LEN
    )
    np.testing.assert_array_equal(probs, ref)
    assert mask.sum() == 0
    np.testing.assert_array_equal(preds, np.ones(len(reviews), dtype=int))


class _NeverHitRunner:
    """始终未命中的桩 runner：验证回退 eager 且结果与默认路径一致。"""

    accel_mode = "eager"
    fallback_reason = None

    def replay_logits(self, items, max_len, head_max_len):
        return None

    def status(self):
        return {"accel_mode": "eager"}


class _AlwaysHitRunner:
    """始终命中的桩 runner：返回固定 logits，验证 predict 链路接线。"""

    accel_mode = "graph"
    fallback_reason = None

    def __init__(self, logits: np.ndarray):
        self._logits = logits

    def replay_logits(self, items, max_len, head_max_len):
        assert len(items) == 2  # 路线A固定 N=2
        return self._logits

    def status(self):
        return {"accel_mode": "graph", "replayed_batches": 1}


def test_predict_with_never_hit_runner_equals_default_bitwise() -> None:
    """桩 runner 每次未命中：batch=2 的结果与不传 runner 逐位一致。"""
    agent = _FakeAgent()
    reviews = ["房间干净整洁", "卫生很差，空调噪音大", "早餐一般", "性价比很高"]
    base = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        head_max_len=HEAD_MAX_LEN,
        max_len=MAX_LEN,
        batch_size=2,
    )
    with_runner = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        head_max_len=HEAD_MAX_LEN,
        max_len=MAX_LEN,
        batch_size=2,
        graph_runner=_NeverHitRunner(),
    )
    for col_base, col_runner in zip(base[:3], with_runner[:3]):  # 0/1/2 逐位一致
        np.testing.assert_array_equal(col_base, col_runner)
    assert with_runner[3].shape == base[3].shape  # latency 为真实测量，不比较


def test_predict_with_always_hit_runner_uses_stub_logits() -> None:
    """桩 runner 每次命中：概率按桩 logits 计算（current 与 average 两条链路）。"""
    agent = _FakeAgent()
    reviews = ["房间干净整洁", "卫生很差，空调噪音大"]
    stub_logits = np.array([[5.0, -5.0], [5.0, -5.0]], dtype=np.float32)
    runner = _AlwaysHitRunner(stub_logits)

    probs, preds, _mask, _lat = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        head_max_len=HEAD_MAX_LEN,
        max_len=MAX_LEN,
        batch_size=2,
        graph_runner=runner,
    )
    expected = np.tile([np.exp(5.0), np.exp(-5.0)], (2, 1))
    expected = expected / expected.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(probs, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(preds, [1, 1])

    probs_avg, _preds_avg, _mask_avg, _lat_avg = predict_with_fallback_timed(
        agent,
        reviews,
        TEMPERATURE,
        head_max_len=HEAD_MAX_LEN,
        max_len=MAX_LEN,
        batch_size=1,
        option_order=OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
        graph_runner=runner,
    )
    # 桩 logits 两个顺序相同，但正类列按选项 key 查（reversed 取槽位 1），
    # 平均概率 = (P_HIGH + 1-P_HIGH)/2 = 0.5 —— 证明 runner 结果经真实
    # 列映射进入 average 链路，而非未接线的恒定输出。
    np.testing.assert_allclose(probs_avg, 0.5, rtol=0, atol=1e-12)


# ---------------------------------------------------------------- predict_csv 摘要


def test_predict_csv_summary_adds_accel_keys_only_with_runner(tmp_path) -> None:
    """摘要键：传入 runner 时新增 accel_mode/cuda_graph_status；不传不新增。"""
    inp = tmp_path / "in.csv"
    inp.write_text(CONTENT_2ROWS, encoding="utf-8")
    run_dir = _write_run_dir(tmp_path)
    holder: dict[str, Any] = {}
    loader = _make_fake_loader(holder)
    agent, run_config, temperature, _sec = loader("m", run_dir, None)

    with_runner = predict_csv(
        "m",
        run_dir,
        inp,
        tmp_path / "with.csv",
        warmup=False,
        preloaded_agent=agent,
        preloaded_run_config=run_config,
        preloaded_temperature=temperature,
        graph_runner=_NeverHitRunner(),
    )
    assert with_runner["accel_mode"] == "eager"
    assert with_runner["cuda_graph_status"]["accel_mode"] == "eager"

    without = predict_csv(
        "m",
        run_dir,
        inp,
        tmp_path / "without.csv",
        warmup=False,
        preloaded_agent=agent,
        preloaded_run_config=run_config,
        preloaded_temperature=temperature,
    )
    assert "accel_mode" not in without  # 默认摘要键集不变
    assert "cuda_graph_status" not in without


# ---------------------------------------------------------------- 常驻服务集成


def _make_service(tmp_path: Path, loader=None, **kwargs: Any) -> InferenceService:
    return InferenceService(
        model_dir=tmp_path / "unused_model",
        run_dir=_write_run_dir(tmp_path),
        repo_root=tmp_path,  # 无 fusion 配置时不使用
        runs_root=tmp_path / "ui_runs",
        loader=loader if loader is not None else _make_fake_loader(),
        warmer=_fake_warmer,
        **kwargs,
    )


def _loader_without_max_len():
    """返回 run_config 缺失 max_len 的假 loader（触发 runner 构造异常路径）。"""
    base = _make_fake_loader()

    def loader(model_dir, run_dir, device=None):
        agent, config, temperature, seconds = base(model_dir, run_dir, device)
        return (
            agent,
            {k: v for k, v in config.items() if k != "max_len"},
            temperature,
            seconds,
        )

    return loader


def test_service_cuda_graph_enabled_degrades_gracefully_on_cpu(tmp_path) -> None:
    """cuda_graph=True：CPU 上捕获回退 eager，服务照常就绪，meta/run_meta 记录。"""
    service = _make_service(tmp_path, cuda_graph=True)
    service.startup()
    assert service.ready is True
    assert service.startup_error is None
    assert service.graph_runner is not None
    assert service.graph_runner.accel_mode == "eager"
    assert service.graph_runner.fallback_reason is not None
    assert service.timings["cuda_graph_capture_sec"] >= 0

    response = service.run_prediction(
        PredictRequest(filename="in.csv", content=CONTENT_2ROWS, mode="sample")
    )
    assert response["status"] == "ok"
    assert response["summary"]["accel_mode"] == "eager"
    meta = json.loads(Path(response["paths"]["meta"]).read_text(encoding="utf-8"))
    assert meta["accel_mode"] == "eager"
    run_meta = json.loads(
        Path(response["paths"]["run_meta"]).read_text(encoding="utf-8")
    )
    assert run_meta["service_startup"]["accel_mode"] == "eager"
    assert run_meta["service_startup"]["cuda_graph_capture_sec"] >= 0


def test_service_default_keeps_no_graph_runner(tmp_path) -> None:
    """默认（cuda_graph=False）：不构造 runner，timings 不新增捕获键。"""
    service = _make_service(tmp_path)
    service.startup()
    assert service.ready is True
    assert service.graph_runner is None
    assert "cuda_graph_capture_sec" not in service.timings

    response = service.run_prediction(
        PredictRequest(filename="in.csv", content=CONTENT_2ROWS, mode="sample")
    )
    assert response["status"] == "ok"
    meta = json.loads(Path(response["paths"]["meta"]).read_text(encoding="utf-8"))
    assert "accel_mode" not in meta  # 默认 meta 键集不变


def test_service_cuda_graph_true_startup_failure_still_ready(tmp_path) -> None:
    """runner 构造本身异常（run_config 缺 max_len）：服务降级 eager 且就绪。"""
    service = _make_service(tmp_path, loader=_loader_without_max_len(), cuda_graph=True)
    service.startup()
    assert service.ready is True
    assert service.graph_runner is None  # 初始化失败：保持 eager，无 runner
    assert service.timings["cuda_graph_capture_sec"] >= 0


def test_service_predict_after_cuda_graph_fallback_uses_eager(tmp_path) -> None:
    """捕获回退后的预测结果与默认服务逐位一致（同一假模型）。"""
    base = _make_service(tmp_path / "base")
    accel = _make_service(tmp_path / "accel", cuda_graph=True)
    base.startup()
    accel.startup()
    request = PredictRequest(filename="in.csv", content=CONTENT_2ROWS, mode="sample")
    resp_base = base.run_prediction(request)
    resp_accel = accel.run_prediction(request)

    def _read(response: dict[str, Any]) -> pd.DataFrame:
        return pd.read_csv(Path(response["paths"]["csv"]))

    out_base, out_accel = _read(resp_base), _read(resp_accel)
    for col in ("id", "pred_label", "confidence"):
        assert out_base[col].tolist() == out_accel[col].tolist()
