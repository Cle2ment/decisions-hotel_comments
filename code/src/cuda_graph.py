"""路线A：N=2 长度分桶 CUDA Graph 捕获/回放（常驻推理服务专用加速）。

职责边界（docs/PERFORMANCE_PROTOCOL.md 路线A）：
- 本模块只负责 桶选择、静态输入/输出缓冲、图捕获、replay 与回退判定；
  温度校准、标签判定、fusion 与逐行计时仍在 predict 模块，输入编码复用
  ``train.build_items`` 与 laya 的 ``encode_item`` / ``collate_items``，
  不实现第二套前向或预测逻辑；
- 默认不构造本模块：只有常驻服务显式开启（``cuda_graph=True``）并在启动时
  （``load_head`` + ``model.eval()`` 之后、首条请求之前）一次性捕获全部桶；
  冷启动与默认服务行为保持 eager，逐位不变。

回退与记录：
- 启动条件不满足（设备不是 CUDA / torch 无 CUDA / 模型在训练态 / 捕获异常）
  → 整体回退 eager，``accel_mode="eager"``，``fallback_reason`` 记录原因；
- 单个批次不满足（N!=2、自然长度超出最大桶、marker 数与捕获不一致、
  max_len/head_max_len 与捕获不一致、桶未捕获）→ 该批次回退 eager，
  计数与最近原因记录在 runner 状态，不影响其他批次；
- 捕获耗时单列（``capture_sec`` / 服务的 ``cuda_graph_capture_sec``），
  不在首条请求临时捕获。

正确性约定：
- 输出 logits 每次 replay 后立即 clone，避免被后续 replay 覆盖；
- 静态缓冲写入与 replay 全程在单任务锁内完成，避免并发写静态缓冲串批；
- 桶按降序捕获并共享同一 memory pool（replay 已被单任务锁串行化，符合
  PyTorch 对共享 pool 的使用约束），先捕获最大桶以确定 pool 容量；
- 输入批次与生产同一编码管线（encode_item + collate_items），再填充到
  桶长度：pad 区 attention_mask=0，对带 mask 的前向数学上无贡献。
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from laya.common import collate_items
from laya.train import encode_item

from train import build_items

#: 预注册长度桶（升序）：桶 = 该批填充后的固定序列长度（捕获形状）。
CUDA_GRAPH_BUCKETS: tuple[int, ...] = (96, 128, 192, 256, 384, 512)

#: 路线A固定批次 N=2；N!=2 的批次一律回退 eager。
CUDA_GRAPH_BATCH_SIZE = 2

#: 路线A固定二分类：每条 item 的选项 marker 数 K=2（与 SENTIMENT_QUESTION 一致）。
_BINARY_MARKER_WIDTH = 2

#: 捕获前侧流预热次数（触发 cuDNN/cuBLAS 工作区等 lazy init，避免进入捕获段）。
_CAPTURE_WARMUP_ITERS = 3

#: 捕获用固定短评论（非测试数据，只决定捕获批次的 token 形状，短于全部桶）。
_CAPTURE_REVIEWS = ("房间干净，服务热情。", "位置很好，早餐丰富，下次还会再来。")


@dataclass
class _BucketGraph:
    """一个长度桶的静态缓冲与已捕获图。

    静态输入缓冲在每次 replay 前整块重写为「填充到桶长的当前批次」
    （ids 补 pad_id、attention 补 0），不保留任何上一批内容；输出 logits
    为静态张量，replay 后由调用方立即 clone。``graph`` 只被 ``replay()``
    调用；类型放宽为 Any 以便单元测试注入 CPU 桩图（不触 GPU）。
    """

    bucket_len: int
    marker_width: int
    graph: Any  # 运行时为 torch.cuda.CUDAGraph；测试注入只实现 replay() 的桩
    input_ids: torch.Tensor  # (N, bucket_len) int64
    attention_mask: torch.Tensor  # (N, bucket_len) int64
    marker_pos: torch.Tensor  # (N, marker_width) int64
    marker_mask: torch.Tensor  # (N, marker_width) bool
    qtype: torch.Tensor  # (N,) int64
    logits: torch.Tensor  # (N, marker_width) float32 静态输出


def _collate_batch(
    tok, items: list[dict[str, Any]], max_len: int, head_max_len: int
) -> dict[str, torch.Tensor]:
    """与 compute_logits 相同的编码+collate 管线（CPU 张量）。"""
    return collate_items(
        [[encode_item(tok, it, max_len, head_max_len) for it in items]],
        tok.pad_token_id,
    )


def _pad_batch_to_bucket(
    batch: dict[str, torch.Tensor], bucket_len: int, pad_id: int
) -> dict[str, torch.Tensor]:
    """把 collate 后的自然批次填充到桶长：ids 补 pad_id、attention 补 0。

    每次回放都必须整块重写（而非只写 ``[:natural_len]``）：上一批更长的
    实际 token 区若残留，会让下一批更短的批次继续 attend 到上一批内容。
    """
    n, natural = int(batch["input_ids"].shape[0]), int(batch["input_ids"].shape[1])
    if natural > bucket_len:
        raise ValueError(f"自然长度 {natural} 超出桶 {bucket_len}")
    ids = torch.full((n, bucket_len), int(pad_id), dtype=torch.int64)
    att = torch.zeros((n, bucket_len), dtype=torch.int64)
    ids[:, :natural] = batch["input_ids"]
    att[:, :natural] = batch["attention_mask"]
    return {**batch, "input_ids": ids, "attention_mask": att}


def _copy_batch_into(
    buffers: dict[str, torch.Tensor],
    device: torch.device,
    batch: dict[str, torch.Tensor],
) -> None:
    """把（已填充到桶长的）CPU 批次整块写入静态缓冲（调用方持有单任务锁）。

    全量覆盖：静态缓冲不保留任何上一批的内容。跨设备 copy 在当前流上
    完成，随后的 replay 位于同一流，顺序天然正确。
    """
    buffers["input_ids"].copy_(batch["input_ids"].to(device))
    buffers["attention_mask"].copy_(batch["attention_mask"].to(device))
    buffers["marker_pos"].copy_(batch["marker_pos"].to(device))
    buffers["marker_mask"].copy_(batch["marker_mask"].to(device))
    buffers["qtype"].copy_(batch["qtype"].to(device))


class CudaGraphRunner:
    """N=2 分桶 CUDA Graph 的捕获/回放器；任何不满足的条件都回退 eager。

    生命周期：服务启动时构造 → ``capture()`` 一次（失败自动回退 eager）→
    每个批次经 ``replay_logits`` 尝试回放，未命中返回 None（调用方回退
    eager，见 ``predict._compute_logits_accel``）。
    """

    def __init__(
        self,
        model,
        tok,
        device: str | torch.device,
        max_len: int,
        head_max_len: int,
        buckets: tuple[int, ...] = CUDA_GRAPH_BUCKETS,
        warmup_iters: int = _CAPTURE_WARMUP_ITERS,
    ) -> None:
        bucket_list = tuple(int(b) for b in buckets)
        if not bucket_list or bucket_list != tuple(sorted(set(bucket_list))):
            raise ValueError(f"桶必须为非空、升序且不重复: {buckets!r}")
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.max_len = int(max_len)
        self.head_max_len = int(head_max_len)
        self.buckets = bucket_list
        self.warmup_iters = int(warmup_iters)
        self.accel_mode = "eager"  # "graph" 仅在全部桶捕获成功后置位
        self.fallback_reason: str | None = None  # 启动级回退原因（整体回退）
        self.capture_sec = 0.0
        self.bucket_capture_sec: dict[int, float] = {}
        self.replayed_batches = 0
        self.eager_fallback_batches = 0
        self.last_eager_fallback_reason: str | None = None
        self._graphs: dict[int, _BucketGraph] = {}
        self._pool: Any = None  # 桶间共享的 graph memory pool 句柄
        self._lock = threading.Lock()  # 单任务锁：静态缓冲写入 + replay 串行化

    @property
    def enabled(self) -> bool:
        """图模式是否可用（捕获成功且至少一个桶就绪）。"""
        return self.accel_mode == "graph" and bool(self._graphs)

    # ------------------------------------------------------------- 桶选择

    def select_bucket(self, seq_len: int) -> int | None:
        """自然序列长度的最小覆盖桶；超出最大桶返回 None（调用方回退 eager）。"""
        for bucket in self.buckets:
            if bucket >= seq_len:
                return bucket
        return None

    # ------------------------------------------------------------- 捕获

    def capture(self) -> None:
        """捕获全部桶；必须在 ``load_head`` 与 ``model.eval()`` 之后、服务启动时调用一次。

        任何失败都整体回退 eager（``accel_mode="eager"`` + ``fallback_reason``），
        不抛出异常，服务启动不因此中断。
        """
        if self.enabled:
            return
        if self.device.type != "cuda":
            self._disable(f"设备不是 CUDA（{self.device}），路线A仅支持 CUDA")
            return
        if not torch.cuda.is_available():
            self._disable("torch.cuda.is_available()=False，无法捕获 CUDA Graph")
            return
        if bool(getattr(self.model, "training", False)):
            self._disable("模型处于训练态；必须在 load_head + model.eval() 之后捕获")
            return
        try:
            self._capture_all()
        except Exception as exc:  # noqa: BLE001 — 捕获失败按协议整体回退 eager
            self._graphs.clear()
            self._pool = None
            self._disable(f"捕获失败: {type(exc).__name__}: {exc}")
            return
        self.accel_mode = "graph"
        print(
            f"CUDA Graph 捕获完成: buckets={sorted(self._graphs)} "
            f"耗时 {self.capture_sec:.3f}s",
            file=sys.stderr,
            flush=True,
        )

    def _disable(self, reason: str) -> None:
        """整体回退 eager 并记录原因（不抛出）。"""
        self.accel_mode = "eager"
        self.fallback_reason = reason
        print(f"CUDA Graph 不可用（保持 eager）: {reason}", file=sys.stderr, flush=True)

    def _capture_all(self) -> None:
        """按降序捕获全部桶（最大桶先确定共享 pool 容量），累计捕获耗时。"""
        items, skipped = build_items(
            self.tok, list(_CAPTURE_REVIEWS), [1, 1], self.max_len, self.head_max_len
        )
        if len(items) != CUDA_GRAPH_BATCH_SIZE:
            raise RuntimeError(
                f"捕获批次无法编码（skipped={skipped}），需要恰好 "
                f"{CUDA_GRAPH_BATCH_SIZE} 条"
            )
        for bucket_len in sorted(self.buckets, reverse=True):
            t0 = time.perf_counter()
            self._capture_bucket(items, bucket_len)
            self.bucket_capture_sec[bucket_len] = time.perf_counter() - t0
        self.capture_sec = sum(self.bucket_capture_sec.values())

    def _capture_bucket(self, items: list[dict[str, Any]], bucket_len: int) -> None:
        """捕获单个长度桶：静态缓冲 + 侧流预热 + 图捕获（共享 pool）。"""
        batch = _collate_batch(self.tok, items, self.max_len, self.head_max_len)
        n = int(batch["input_ids"].shape[0])
        natural_len = int(batch["input_ids"].shape[1])
        marker_width = int(batch["marker_pos"].shape[1])
        if n != CUDA_GRAPH_BATCH_SIZE:
            raise RuntimeError(f"捕获批次 N={n} != {CUDA_GRAPH_BATCH_SIZE}")
        if marker_width != _BINARY_MARKER_WIDTH:
            raise RuntimeError(
                f"路线A固定二分类 K={_BINARY_MARKER_WIDTH}，捕获批次 K={marker_width}"
            )
        if natural_len > bucket_len:
            raise RuntimeError(f"捕获批次自然长度 {natural_len} 超出桶 {bucket_len}")

        buffers = {
            "input_ids": torch.full(
                (CUDA_GRAPH_BATCH_SIZE, bucket_len),
                int(self.tok.pad_token_id),
                dtype=torch.int64,
                device=self.device,
            ),
            "attention_mask": torch.zeros(
                (CUDA_GRAPH_BATCH_SIZE, bucket_len),
                dtype=torch.int64,
                device=self.device,
            ),
            "marker_pos": torch.zeros(
                (CUDA_GRAPH_BATCH_SIZE, marker_width),
                dtype=torch.int64,
                device=self.device,
            ),
            "marker_mask": torch.zeros(
                (CUDA_GRAPH_BATCH_SIZE, marker_width),
                dtype=torch.bool,
                device=self.device,
            ),
            "qtype": torch.zeros(
                (CUDA_GRAPH_BATCH_SIZE,), dtype=torch.int64, device=self.device
            ),
        }
        _copy_batch_into(
            buffers,
            self.device,
            _pad_batch_to_bucket(batch, bucket_len, self.tok.pad_token_id),
        )

        # 预热：侧流上跑若干次，触发 lazy init，之后必须与当前流同步再捕获
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(self.warmup_iters):
                self.model(**buffers)
        torch.cuda.current_stream(self.device).wait_stream(side)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        if self._pool is not None:
            with torch.cuda.graph(graph, pool=self._pool), torch.no_grad():
                logits, _aux = self.model(**buffers)
        else:
            with torch.cuda.graph(graph), torch.no_grad():
                logits, _aux = self.model(**buffers)
            self._pool = graph.pool()
        torch.cuda.synchronize(self.device)
        self._graphs[bucket_len] = _BucketGraph(
            bucket_len=bucket_len,
            marker_width=marker_width,
            graph=graph,
            input_ids=buffers["input_ids"],
            attention_mask=buffers["attention_mask"],
            marker_pos=buffers["marker_pos"],
            marker_mask=buffers["marker_mask"],
            qtype=buffers["qtype"],
            logits=logits,
        )

    # ------------------------------------------------------------- 回放

    def replay_logits(
        self, items: list[dict[str, Any]], max_len: int, head_max_len: int
    ) -> np.ndarray | None:
        """一个批次的 Graph 回放；返回 (2, 2) float32 logits，未命中返回 None。

        未命中（调用方回退 eager）的条件：整体未启用、max_len/head_max_len
        与捕获不一致、N!=2、marker 数不一致、自然长度超出最大桶、桶未捕获。
        """
        if not self.enabled:
            return None
        if int(max_len) != self.max_len or int(head_max_len) != self.head_max_len:
            return self._miss(
                f"max_len/head_max_len 与捕获不一致: ({max_len}, {head_max_len})"
                f" != ({self.max_len}, {self.head_max_len})"
            )
        if len(items) != CUDA_GRAPH_BATCH_SIZE:
            return self._miss(
                f"N={len(items)} != {CUDA_GRAPH_BATCH_SIZE}（路线A固定 N=2）"
            )
        with self._lock:
            return self._replay_locked(items)

    def _replay_locked(self, items: list[dict[str, Any]]) -> np.ndarray | None:
        """锁内的实际回放：写入静态缓冲 → replay → 立即 clone 输出。"""
        batch = _collate_batch(self.tok, items, self.max_len, self.head_max_len)
        n = int(batch["input_ids"].shape[0])
        natural_len = int(batch["input_ids"].shape[1])
        marker_width = int(batch["marker_pos"].shape[1])
        if n != CUDA_GRAPH_BATCH_SIZE:
            return self._miss(f"编码后 N={n} != {CUDA_GRAPH_BATCH_SIZE}")
        if marker_width != _BINARY_MARKER_WIDTH:
            return self._miss(
                f"marker 数 K={marker_width} 与捕获 K={_BINARY_MARKER_WIDTH} 不一致"
            )
        bucket_len = self.select_bucket(natural_len)
        if bucket_len is None:
            return self._miss(f"自然长度 {natural_len} 超出最大桶 {self.buckets[-1]}")
        bg = self._graphs.get(bucket_len)
        if bg is None:
            return self._miss(f"桶 {bucket_len} 未捕获")
        _copy_batch_into(
            {
                "input_ids": bg.input_ids,
                "attention_mask": bg.attention_mask,
                "marker_pos": bg.marker_pos,
                "marker_mask": bg.marker_mask,
                "qtype": bg.qtype,
            },
            self.device,
            _pad_batch_to_bucket(batch, bucket_len, self.tok.pad_token_id),
        )
        bg.graph.replay()
        self.replayed_batches += 1
        # 立即 clone：静态输出会被下一次 replay 覆盖
        return bg.logits.clone().float().cpu().numpy()

    def _miss(self, reason: str) -> None:
        """记录一次批次级回退（计数 + 最近原因），返回 None 交调用方走 eager。"""
        self.eager_fallback_batches += 1
        self.last_eager_fallback_reason = reason

    # ------------------------------------------------------------- 状态

    def status(self) -> dict[str, Any]:
        """runner 状态快照（accel_mode / 回退原因 / 计数 / 捕获耗时）。"""
        return {
            "accel_mode": self.accel_mode,
            "fallback_reason": self.fallback_reason,
            "buckets": list(self.buckets),
            "captured_buckets": sorted(self._graphs),
            "batch_size": CUDA_GRAPH_BATCH_SIZE,
            "capture_sec": round(self.capture_sec, 4),
            "bucket_capture_sec": {
                str(k): round(v, 4) for k, v in sorted(self.bucket_capture_sec.items())
            },
            "replayed_batches": self.replayed_batches,
            "eager_fallback_batches": self.eager_fallback_batches,
            "last_eager_fallback_reason": self.last_eager_fallback_reason,
        }
