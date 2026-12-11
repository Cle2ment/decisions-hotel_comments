"""离线预测：CSV(id,review) -> 提交格式 CSV(id,pred_label,confidence,latency_ms) + meta.json。

pred_label 取数据标签约定：1=正向，0=负向；confidence 为温度校准后
预测类别的概率。默认强制 HF_HUB_OFFLINE=1，只从本地快照与运行目录加载。

输入边界（Pass3 加固，与 evaluate 同口径）：
- review 先 fillna('').astype(str)；空文件、重复 id 明确报错；
- 空或纯空白评论不送入模型，走确定性“无文本证据”回退：
  prob_positive=0.5，按 metrics.predict_labels 阈值规则 pred_label=1，
  confidence=0.5，latency_ms=0；不猜测情感、不调用在线 API。

耗时口径（写入逐行 latency_ms 与 meta）：
- batch=1：每行记录 编码+前向+温度概率 的逐条耗时，GPU 每条同步；
- batch=2：按批次计时，批内两行记录同一个“所属批次总耗时”（批次口径，
  不拆分伪造逐条值）；空回退行 latency=0；模型加载时间单列于 meta。
- id/pred_label/confidence 跨复跑必须一致；latency_ms 为真实测量，不复现。

推理选项顺序（run config 的 ``inference_option_order``，正式口径）：
- ``current``（默认）：单次前向，与既有行为逐位一致；
- ``average_current_reversed``：每条非空评论分别用 current 与
  current_reversed 问题各前向一次，同一温度各自 softmax，两顺序概率
  算术平均后再按阈值判定；耗时包含两个顺序的合并前向，meta 如实记录。
  batch=1 时两个顺序的 item 合并为 batch=2 一次前向（逐条耗时口径不变，
  概率与两次独立前向一致，允许浮点微差）；batch=2 时保持每个顺序一批，
  遵守批大小 ≤2。
可选 ``decision_threshold``（默认 0.5）为预测/评测共用的判定阈值。

其他可选能力（默认全部关闭，行为与既有口径逐位一致）：
- 预热：``warmup_agent`` 用固定的非测试短评论按当前推理模式前向一次，
  预热时间计入 meta 的 model_load_sec，不计入任何逐样本 latency；
- 预加载复用：``predict_csv`` 可选传入已加载的
  agent/run_config/temperature/load_seconds（常驻推理服务复用同一模型，
  不实现第二套推理）；不传时仍走 ``load_run`` 冷启动，默认行为逐位不变；
- 混合决策头：run config 的 ``fusion`` 字段（见 ``fusion`` 模块）把 Laya
  概率与 TF-IDF 基线概率加权融合（可选融合后温度校准），fusion 存在时
  逐样本耗时包含 Laya 前向与 baseline 概率计算；
- TF32：run config ``allow_tf32=true`` 或 CLI ``--tf32`` 才启用
  （matmul precision high + cuda/cudnn allow_tf32），默认 FP32 highest 不变。
- CUDA Graph（路线A，见 ``cuda_graph`` 模块）：``predict_csv`` /
  ``predict_with_fallback_timed`` 可选传入常驻服务启动时捕获的
  ``graph_runner``（N=2 长度桶），命中批次优先 Graph 回放，未命中批次
  回退 eager；不传（默认）时调用链与既有实现逐位一致。
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
import torch

from calibration import apply_temperature, load_temperature
from fusion import (
    FusedBaseline,
    baseline_prob_positive,
    fuse_probs,
    fusion_metadata,
    load_fused_baseline,
)
from metrics import predict_labels
from modeling import DEFAULT_HEAD_MAX_LEN, MAX_LEN, load_agent, load_head
from prompting import (
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    build_question_items,
    positive_column,
)
from train import build_items, compute_logits

if TYPE_CHECKING:
    from laya.agent import Agent


class GraphReplayRunner(Protocol):
    """路线A可选加速入口的结构契约（实现见 ``cuda_graph.CudaGraphRunner``）。

    predict 模块不依赖 cuda_graph 实现：任何提供 ``accel_mode`` /
    ``replay_logits`` / ``status`` 的对象都可注入；缺省（None）时行为与
    既有实现逐位一致。
    """

    accel_mode: str

    def replay_logits(
        self, items: list[dict[str, Any]], max_len: int, head_max_len: int
    ) -> np.ndarray | None: ...

    def status(self) -> dict[str, Any]: ...


#: “无文本证据”回退：正类概率 0.5（阈值规则下 prediction=1, confidence=0.5）
FALLBACK_PROB_POSITIVE = 0.5

#: 选项顺序单次前向：与既有行为逐位一致（默认）。
OPTION_ORDER_CURRENT = "current"

#: 选项顺序平均：current 与 current_reversed 各前向一次，概率算术平均。
OPTION_ORDER_AVERAGE_CURRENT_REVERSED = "average_current_reversed"

#: inference_option_order 的全部合法取值（run config 校验口径）。
OPTION_ORDER_CHOICES = (
    OPTION_ORDER_CURRENT,
    OPTION_ORDER_AVERAGE_CURRENT_REVERSED,
)

#: 预测/评测共用的默认判定阈值（与 metrics.DEFAULT_THRESHOLD 一致）。
DEFAULT_DECISION_THRESHOLD = 0.5

#: 预热用的固定短评论：通用措辞，不属于任何数据集划分，不进入指标与逐样本计时。
WARMUP_REVIEW = "房间干净整洁，前台服务热情，早餐也不错，下次还会考虑入住。"


def enable_offline() -> None:
    """在导入/加载模型前调用，禁止任何 Hub 网络访问。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def is_empty_review(review: str) -> bool:
    """空或纯空白评论（不送入模型的判定口径）。"""
    return not review.strip()


def read_prediction_input(
    path: str | Path,
    required: tuple[str, ...] = ("id", "review"),
    encoding: str = "utf-8-sig",
) -> pd.DataFrame:
    """读取并校验预测/评测输入：review 归一化，空文件与重复 id 报错。

    默认 ``encoding="utf-8-sig"``，同时兼容 UTF-8 与 UTF-8-BOM。
    ``keep_default_na=False``：字面 "NA"/"NULL"/"None"/"nan"/"N/A" 等仍是
    普通评论文本（非空，送模型）；只有真正的空字段才是 ""，走回退。
    """
    df = pd.read_csv(path, keep_default_na=False, encoding=encoding, dtype={"id": str})
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列 {sorted(missing)}，实际: {list(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{path} 没有任何数据行（空文件）")
    if df["id"].duplicated().any():
        dups = df.loc[df["id"].duplicated(), "id"].tolist()
        raise ValueError(f"{path} 存在重复 id: {dups[:5]}（共 {len(dups)} 个）")
    df["review"] = df["review"].fillna("").astype(str)
    return df


def fallback_mask(reviews: list[str]) -> np.ndarray:
    """布尔掩码：True 表示该行走“无文本证据”回退，不送入模型。"""
    return np.array([is_empty_review(r) for r in reviews], dtype=bool)


def load_run(
    model_dir: str | Path, run_dir: str | Path, device: str | None = None
) -> tuple[Agent, dict, float, float]:
    """加载本地快照 + 已保存决策头 + 温度；返回 (agent, run_config, temperature, load_seconds)。"""
    run = Path(run_dir)
    with open(run / "config.json", encoding="utf-8") as f:
        run_config = json.load(f)
    temperature = load_temperature(run / "temperature.json")
    t0 = time.perf_counter()
    agent = load_agent(model_dir, device=device)
    load_head(agent.model, run)
    agent.model.eval()
    return agent, run_config, temperature, time.perf_counter() - t0


def validate_option_order(option_order) -> str:
    """校验 inference_option_order；非法值报错，合法值原样返回。"""
    if option_order not in OPTION_ORDER_CHOICES:
        raise ValueError(
            f"inference_option_order 只允许 {OPTION_ORDER_CHOICES}，得到 {option_order!r}"
        )
    return option_order


def validate_decision_threshold(threshold) -> float:
    """校验 decision_threshold：数值且位于 [0, 1]；返回 float。"""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"decision_threshold 必须是 [0,1] 内的数值，得到 {threshold!r}")
    value = float(threshold)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"decision_threshold 必须位于 [0,1]，得到 {threshold!r}")
    return value


def resolve_inference_options(run_config: dict) -> tuple[str, float]:
    """从 run config 读取推理配置：返回 (inference_option_order, decision_threshold)。

    两者均可缺省：缺省即 current / 0.5，与既有单顺序阈值行为逐位一致；
    非法值直接报错（预测与评测共用同一套校验）。
    """
    option_order = validate_option_order(
        run_config.get("inference_option_order", OPTION_ORDER_CURRENT)
    )
    threshold = validate_decision_threshold(
        run_config.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)
    )
    return option_order, threshold


def resolve_allow_tf32(run_config: dict) -> bool:
    """从 run config 读取 ``allow_tf32``（默认 False）；非 bool 直接报错。"""
    value = run_config.get("allow_tf32", False)
    if not isinstance(value, bool):
        raise TypeError(f"allow_tf32 必须是 bool，得到 {value!r}")
    return value


def enable_tf32() -> None:
    """启用 TF32：matmul precision high + cuda/cudnn allow_tf32。

    仅在 run config ``allow_tf32=true`` 或 CLI ``--tf32`` 时由调用方显式
    触发；默认不做任何全局设置，保持 FP32 highest。
    """
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def warmup_agent(agent, run_config: dict, temperature: float) -> float:
    """用固定的非测试短评论按当前推理模式前向一次，返回预热秒数。

    推理模式由 run config 的 ``inference_option_order`` 决定（缺省 current
    单次前向；average_current_reversed 合并 batch=2 一次前向）。预热时间
    由调用方计入 model_load_sec，不计入任何逐样本 latency。
    """
    option_order, _ = resolve_inference_options(run_config)
    max_len = int(run_config.get("max_len", MAX_LEN))
    head_max_len = int(run_config.get("head_max_len", DEFAULT_HEAD_MAX_LEN))
    is_cuda = getattr(agent.device, "type", None) == "cuda"
    t0 = time.perf_counter()
    if option_order == OPTION_ORDER_AVERAGE_CURRENT_REVERSED:
        _forward_average_option_order_probs(
            agent, [WARMUP_REVIEW], temperature, max_len, head_max_len, batch_size=1
        )
    else:
        items, skipped = build_items(
            agent.tok, [WARMUP_REVIEW], [1], max_len, head_max_len
        )
        if len(items) != 1:
            raise ValueError(f"预热评论无法编码（{skipped}）")
        compute_logits(
            agent.model,
            agent.tok,
            items,
            agent.device,
            max_len,
            head_max_len,
            batch_size=1,
        )
    if is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def average_option_order_probs(
    probs_current: np.ndarray, probs_reversed: np.ndarray
) -> np.ndarray:
    """两个选项顺序的 (N,2) [pos, neg] 校准概率逐元素算术平均。

    等价于对正类概率取算术平均（负类列随之互补，行概率仍和为 1）；
    行序与输入一致。供 average_current_reversed 推理与测试复用。
    """
    a = np.asarray(probs_current, dtype=np.float64)
    b = np.asarray(probs_reversed, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape[-1] != 2:
        raise ValueError(f"两顺序概率形状应为相同的 (N,2): {a.shape} vs {b.shape}")
    return (a + b) / 2.0


def _probs_pos_neg(
    logits: np.ndarray, temperature: float, question: dict
) -> np.ndarray:
    """(N,2) logits + 温度 → (N,2) [pos, neg] 校准概率；列号按选项 key 查。

    复用 prompting.positive_column，不硬编码“槽位 0 = positive”：
    reversed 问题（negative 在前）的正类列号为 1。
    """
    probs = apply_temperature(logits, temperature)
    pos_col = positive_column(question)
    neg_col = 1 - pos_col  # 二分类：option_keys 保证恰好覆盖正/负两个 key
    return np.stack([probs[:, pos_col], probs[:, neg_col]], axis=-1)


def _forward_average_option_order_probs(
    agent,
    reviews: list[str],
    temperature: float,
    max_len: int,
    head_max_len: int,
    batch_size: int,
    graph_runner: GraphReplayRunner | None = None,
) -> np.ndarray:
    """非空评论块的双顺序前向：current 与 current_reversed 各前向一次。

    同一温度对两个问题各自 softmax，返回 (N,2) [pos, neg] 概率的算术平均
    （见 ``average_option_order_probs``）。item 构建复用
    ``prompting.build_question_items``（target 按选项 key 映射，不影响前向）。

    batch_size=1 时把每条评论的 current/reversed 两个 item 合并成 batch=2
    一次前向（每条评论一次前向，概率与两次独立前向一致，允许浮点微差）；
    batch_size=2 时保持每个顺序一批（两批前向），遵守批大小 ≤2。
    ``graph_runner`` 非 None 时 N=2 块优先 Graph 回放（见
    ``_compute_logits_accel``），未命中块回退 eager。调用方计时必须包含
    全部前向。
    """
    items_by_order: list[list[dict]] = []
    for question in (QUESTION_CURRENT, QUESTION_CURRENT_REVERSED):
        items, _valid, skipped = build_question_items(
            agent.tok,
            reviews,
            [1] * len(reviews),
            question,
            max_len=max_len,
            head_max_len=head_max_len,
        )
        if len(items) != len(reviews):
            raise ValueError(
                f"有评论无法编码（{skipped}），输入 {len(reviews)} 条仅 "
                f"{len(items)} 条可用"
            )
        items_by_order.append(items)
    if batch_size == 1:
        # 合并前向：按 [cur_0, rev_0, cur_1, rev_1, ...] 交错，batch=2 切块
        # 使每块恰好是一条评论的两个顺序，一次前向完成。
        merged = [
            item for pair in zip(items_by_order[0], items_by_order[1]) for item in pair
        ]
        logits = _compute_logits_accel(
            agent, merged, max_len, head_max_len, 2, graph_runner
        )
        logits_by_order = [logits[0::2], logits[1::2]]
    else:
        logits_by_order = [
            _compute_logits_accel(
                agent, items, max_len, head_max_len, batch_size, graph_runner
            )
            for items in items_by_order
        ]
    probs_by_order = [
        _probs_pos_neg(logits, temperature, question)
        for logits, question in zip(
            logits_by_order, (QUESTION_CURRENT, QUESTION_CURRENT_REVERSED)
        )
    ]
    return average_option_order_probs(probs_by_order[0], probs_by_order[1])


def _compute_logits_accel(
    agent,
    items: list[dict[str, Any]],
    max_len: int,
    head_max_len: int,
    batch_size: int,
    graph_runner: GraphReplayRunner | None,
) -> np.ndarray:
    """前向入口：优先 Graph 回放（可选加速），未命中批次回退 eager compute_logits。

    graph_runner 为 None（默认）时与既有 compute_logits 路径逐位一致；
    非 None 时按 batch_size 切块，每块优先 ``replay_logits``，未命中
    （N!=2、超桶等）的块回退 eager（逐块口径与原实现一致）。
    """
    if graph_runner is None:
        return compute_logits(
            agent.model,
            agent.tok,
            items,
            agent.device,
            max_len,
            head_max_len,
            batch_size=batch_size,
        )
    if len(items) <= batch_size:
        logits = graph_runner.replay_logits(items, max_len, head_max_len)
        if logits is not None:
            return logits
        return compute_logits(
            agent.model,
            agent.tok,
            items,
            agent.device,
            max_len,
            head_max_len,
            batch_size=batch_size,
        )
    outs = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        logits = graph_runner.replay_logits(chunk, max_len, head_max_len)
        if logits is None:
            logits = compute_logits(
                agent.model,
                agent.tok,
                chunk,
                agent.device,
                max_len,
                head_max_len,
                batch_size=len(chunk),
            )
        outs.append(logits)
    return np.concatenate(outs, axis=0)


def predict_probs(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
    batch_size: int = 1,
) -> np.ndarray:
    """逐条（默认 batch=1）前向，返回校准后 (N,2) 概率 [pos, neg]；输入必须全部非空。"""
    items, skipped = build_items(
        agent.tok, reviews, [1] * len(reviews), max_len, head_max_len
    )
    if len(items) != len(reviews):
        raise ValueError(
            f"有评论无法编码（{skipped}），输入 {len(reviews)} 条仅 {len(items)} 条可用"
        )
    logits = compute_logits(
        agent.model,
        agent.tok,
        items,
        agent.device,
        max_len,
        head_max_len,
        batch_size=batch_size,
    )
    return apply_temperature(logits, temperature)


def predict_probs_positive(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
    batch_size: int = 1,
) -> np.ndarray:
    """校准后 prob_positive（选项0=positive）；输入必须全部非空。"""
    return predict_probs(
        agent, reviews, temperature, head_max_len, max_len, batch_size=batch_size
    )[:, 0]


def predict_reviews(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """逐条（默认 batch=1）预测，返回 (预测标签 0/1, 校准后置信度)。输入必须全部非空。"""
    probs = predict_probs(
        agent, reviews, temperature, head_max_len, max_len, batch_size
    )
    preds = predict_labels(probs[:, 0])  # >=0.5 判正，与 metrics/evaluate 同口径
    return preds, probs.max(axis=-1)


def predict_with_fallback(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对任意输入预测：非空走模型，空/纯空白走 0.5/0.5 回退。

    返回 ((N,2) 概率 [pos, neg], prediction, fallback_mask)；行序与输入一致。
    非空行的概率与逐条模型前向逐位一致（同一 softmax 两列，不经 1-p 重算）。
    """
    mask = fallback_mask(reviews)
    probs = np.full((len(reviews), 2), FALLBACK_PROB_POSITIVE, dtype=np.float64)
    nonempty = [r for r, m in zip(reviews, mask) if not m]
    if nonempty:
        probs[~mask] = predict_probs(
            agent, nonempty, temperature, head_max_len, max_len
        )
    preds = predict_labels(probs[:, 0])
    return probs, preds, mask


def predict_with_fallback_timed(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
    batch_size: int = 1,
    option_order: str = OPTION_ORDER_CURRENT,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
    fusion: FusedBaseline | None = None,
    graph_runner: GraphReplayRunner | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """带逐行耗时的预测：返回 ((N,2) 概率, prediction, fallback_mask, latency_ms)。

    耗时口径（真实测量，不伪造）：
    - batch=1：每行记录该行 编码+前向+温度概率 的耗时，GPU 每条同步；
    - batch=2：按批次计时（批内编码+前向+温度概率+GPU 同步），批内每行
      记录同一个“所属批次总耗时”；不与 batch=1 的逐条口径混用比较。
    - option_order="average_current_reversed"：每条评论 current 与
      current_reversed 各前向一次（同一温度各自 softmax 后概率算术平均），
      计时段包含两次前向，其余口径不变；batch=1 时两个顺序合并为
      batch=2 一次前向，batch=2 时保持每个顺序一批（批大小 ≤2）。
    - fusion 存在时：批内 baseline 概率计算在计时段内（耗时包含
      Laya 与 baseline）；空行回退的 Laya 0.5 与 baseline 概率按同一
      权重融合（不计时，latency 仍为 0）；无 fusion 时回退恒为 0.5。
    - graph_runner 非 None（路线A可选加速）：N=2 批次优先 CUDA Graph 回放，
      未命中批次回退 eager；计时口径不变（耗时包含实际执行的前向）。
    空/纯空白行走确定性回退，latency=0，不调用模型。
    prediction 按 decision_threshold 统一判定（默认 0.5，与既有行为一致）。
    """
    if batch_size not in (1, 2):
        raise ValueError(f"batch_size 只允许 1 或 2，得到 {batch_size}")
    option_order = validate_option_order(option_order)
    threshold = validate_decision_threshold(decision_threshold)
    mask = fallback_mask(reviews)
    probs = np.full((len(reviews), 2), FALLBACK_PROB_POSITIVE, dtype=np.float64)
    latencies = np.zeros(len(reviews), dtype=np.float64)
    nonempty_idx = np.nonzero(~mask)[0]
    is_cuda = getattr(agent.device, "type", None) == "cuda"
    for start in range(0, nonempty_idx.size, batch_size):
        idx = nonempty_idx[start : start + batch_size]
        chunk = [reviews[i] for i in idx]
        t0 = time.perf_counter()
        if option_order == OPTION_ORDER_AVERAGE_CURRENT_REVERSED:
            batch_probs = _forward_average_option_order_probs(
                agent,
                chunk,
                temperature,
                max_len,
                head_max_len,
                batch_size,
                graph_runner,
            )
        else:
            items, skipped = build_items(
                agent.tok, chunk, [1] * len(chunk), max_len, head_max_len
            )
            if len(items) != len(chunk):
                raise ValueError(
                    f"有评论无法编码（{skipped}），批内 {len(chunk)} 条仅 {len(items)} 条可用"
                )
            logits = _compute_logits_accel(
                agent, items, max_len, head_max_len, batch_size, graph_runner
            )
            batch_probs = apply_temperature(logits, temperature)
        if fusion is not None:
            batch_probs = fuse_probs(
                batch_probs,
                baseline_prob_positive(fusion.pipeline, chunk),
                fusion.config,
                calibrator=fusion.calibrator,
            )
        if is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        probs[idx] = batch_probs
        latencies[idx] = elapsed_ms  # batch=1 即逐条耗时；batch=2 为批次口径
    if fusion is not None and mask.any():
        # 空行回退：Laya 0.5 与 baseline 概率按同一权重融合（确定性，不计时）
        fallback_reviews = [r for r, m in zip(reviews, mask) if m]
        probs[mask] = fuse_probs(
            np.full((int(mask.sum()), 2), FALLBACK_PROB_POSITIVE, dtype=np.float64),
            baseline_prob_positive(fusion.pipeline, fallback_reviews),
            fusion.config,
            calibrator=fusion.calibrator,
        )
    preds = predict_labels(probs[:, 0], threshold)
    return probs, preds, mask, latencies


def predict_csv(
    model_dir: str | Path,
    run_dir: str | Path,
    input_csv: str | Path,
    output_csv: str | Path,
    device: str | None = None,
    topic: int = 1,
    batch_size: int = 1,
    warmup: bool = True,
    tf32: bool = False,
    repo_root: str | Path | None = None,
    *,
    preloaded_agent: Agent | None = None,
    preloaded_run_config: dict | None = None,
    preloaded_temperature: float | None = None,
    preloaded_load_seconds: float | None = None,
    graph_runner: GraphReplayRunner | None = None,
) -> dict:
    """完整离线预测流程：写提交格式 CSV + ``<output>.meta.json``，返回运行摘要。

    输出固定列 ``id,pred_label,confidence,latency_ms``；行序与输入 id 一致。
    id/pred_label/confidence 跨复跑一致；latency_ms 与 meta 耗时为真实测量。
    推理配置（``inference_option_order`` / ``decision_threshold`` / ``fusion``
    / ``allow_tf32``）从已保存的 run config 读取（缺省 current / 0.5 /
    不融合 / 不启用 TF32，行为与既有单次前向逐位一致），不要求 CLI 传入
    任何额外必填参数。

    warmup=True（默认）时模型加载后先按当前推理模式预热一次，预热与
    baseline 加载时间一并计入 meta 的 model_load_sec；tf32=True 或 run
    config ``allow_tf32=true`` 时启用 TF32（默认 FP32 highest 不变）。

    预加载复用（常驻推理服务专用，全部为 keyword-only 可选参数）：
    ``preloaded_agent`` 非空时跳过 ``load_run``，直接使用传入的
    agent/run_config/temperature（后两者必须同时提供），模型不重新加载；
    ``preloaded_load_seconds`` 为服务启动时的模型加载耗时（缺省 0.0，计入
    meta 的 model_load_sec）。此时调用方应传 ``warmup=False``（预热已在
    服务启动时完成），返回摘要额外带 ``model_reused=True``。仅提供部分预加载
    参数（如只有 run_config 而无 agent）会被静默忽略，故直接报错。四个参数
    全部缺省时与既有冷启动行为逐位一致（摘要不新增任何键）。

    CUDA Graph 加速（keyword-only ``graph_runner``，路线A）：传入常驻服务
    启动时捕获的 ``cuda_graph.CudaGraphRunner`` 后，N=2 批次优先 Graph 回放，
    未命中批次回退 eager；摘要新增 ``accel_mode`` 与 ``cuda_graph_status``。
    缺省（默认）完全不触碰该入口，行为与既有实现逐位一致。
    """
    from submission_io import build_meta, write_meta, write_submission

    if topic != 1:
        raise ValueError(f"当前只支持 --topic 1，得到 {topic}")
    if batch_size not in (1, 2):
        raise ValueError(f"batch_size 只允许 1 或 2，得到 {batch_size}")

    if preloaded_agent is not None:
        if preloaded_run_config is None or preloaded_temperature is None:
            raise ValueError(
                "预加载复用必须同时提供 preloaded_agent/preloaded_run_config/"
                f"preloaded_temperature，得到 run_config={preloaded_run_config!r}, "
                f"temperature={preloaded_temperature!r}"
            )
        agent = preloaded_agent
        run_config = preloaded_run_config
        temperature = preloaded_temperature
        load_seconds = (
            0.0 if preloaded_load_seconds is None else float(preloaded_load_seconds)
        )
        model_reused = True
    else:
        if (
            preloaded_run_config is not None
            or preloaded_temperature is not None
            or preloaded_load_seconds is not None
        ):
            raise ValueError(
                "预加载参数必须从 preloaded_agent 开始配套提供；只给 "
                "run_config/temperature/load_seconds 会被静默忽略，故直接报错"
            )
        agent, run_config, temperature, load_seconds = load_run(
            model_dir, run_dir, device
        )
        model_reused = False
    option_order, decision_threshold = resolve_inference_options(run_config)
    if tf32 or resolve_allow_tf32(run_config):
        enable_tf32()

    # baseline 加载与预热均计入 model_load_sec，不进入逐样本计时
    t_prepare = time.perf_counter()
    fusion = load_fused_baseline(run_config, repo_root)
    warmup_seconds = warmup_agent(agent, run_config, temperature) if warmup else 0.0
    load_seconds += time.perf_counter() - t_prepare

    df = read_prediction_input(input_csv)
    reviews = df["review"].tolist()

    t0 = time.perf_counter()
    probs, preds, mask, latencies = predict_with_fallback_timed(
        agent,
        reviews,
        temperature,
        head_max_len=run_config["head_max_len"],
        max_len=run_config["max_len"],
        batch_size=batch_size,
        option_order=option_order,
        decision_threshold=decision_threshold,
        fusion=fusion,
        graph_runner=graph_runner,
    )
    if agent.device.type == "cuda":
        torch.cuda.synchronize()
    infer_seconds = time.perf_counter() - t0

    confs = probs.max(axis=-1)  # softmax 原始两列取 max，与加固前逐位一致
    out = pd.DataFrame(
        {
            "id": df["id"],
            "pred_label": preds,
            "confidence": np.round(confs, 6),
            "latency_ms": np.round(latencies, 3),
        }
    )
    out_path = write_submission(out, output_csv)
    meta = build_meta(
        topic=topic,
        num_samples=len(out),
        batch_size=batch_size,
        device=str(agent.device),
        model_load_sec=load_seconds,
        inference_sec=infer_seconds,
    )
    meta_path = write_meta(meta, out_path)
    latency_scope = (
        "batch=1 逐条：编码+前向+温度概率，GPU 每条同步"
        if batch_size == 1
        else "batch=2 批次口径：批内每行记录所属批次总耗时，GPU 每批同步"
    )
    if option_order == OPTION_ORDER_AVERAGE_CURRENT_REVERSED:
        latency_scope = (
            "average_current_reversed：每条评论 current 与 current_reversed "
            "各前向一次（同一温度各自 softmax 后概率算术平均），耗时包含两个顺序的合并前向；"
            + latency_scope
        )
    if fusion is not None:
        latency_scope = (
            "fusion：耗时包含 Laya 前向、baseline 概率计算与可选校准；"
            "空行回退按同一权重融合并校准（latency=0）；"
        ) + latency_scope
    summary: dict = {
        "rows": len(out),
        "output": str(out_path),
        "meta": str(meta_path),
        "meta_content": meta,
        "temperature": temperature,
        "inference_option_order": option_order,
        "decision_threshold": decision_threshold,
        "empty_review_fallback_count": int(mask.sum()),
        "fusion": fusion_metadata(fusion.config if fusion is not None else None),
        "warmup": warmup,
        "warmup_sec": round(warmup_seconds, 4),
        "allow_tf32": tf32 or resolve_allow_tf32(run_config),
        "latency_scope": latency_scope,
    }
    if graph_runner is not None:
        # 可选加速入口：仅显式传入 runner 时新增（冷启动摘要键集不变）
        summary["accel_mode"] = graph_runner.accel_mode
        summary["cuda_graph_status"] = graph_runner.status()
    if model_reused:
        # 仅预加载复用时新增；冷启动摘要保持既有键逐位不变
        summary["model_reused"] = True
    return summary
