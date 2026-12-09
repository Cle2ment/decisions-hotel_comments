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
  算术平均后再按阈值判定；耗时包含两次前向，meta 如实记录。
可选 ``decision_threshold``（默认 0.5）为预测/评测共用的判定阈值。
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from .calibration import apply_temperature, load_temperature
from .metrics import predict_labels
from .modeling import load_agent, load_head
from .prompting import (
    QUESTION_CURRENT,
    QUESTION_CURRENT_REVERSED,
    build_question_items,
    positive_column,
)
from .train import build_items, compute_logits

if TYPE_CHECKING:
    from laya.agent import Agent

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
    df = pd.read_csv(path, keep_default_na=False, encoding=encoding)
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
) -> np.ndarray:
    """非空评论块的双顺序前向：current 与 current_reversed 各前向一次。

    同一温度对两个问题各自 softmax，返回 (N,2) [pos, neg] 概率的算术平均
    （见 ``average_option_order_probs``）。item 构建复用
    ``prompting.build_question_items``（target 按选项 key 映射，不影响前向）；
    调用方计时必须包含两次前向。
    """
    probs_by_order: list[np.ndarray] = []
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
        logits = compute_logits(
            agent.model,
            agent.tok,
            items,
            agent.device,
            max_len,
            head_max_len,
            batch_size=batch_size,
        )
        probs_by_order.append(_probs_pos_neg(logits, temperature, question))
    return average_option_order_probs(probs_by_order[0], probs_by_order[1])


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """带逐行耗时的预测：返回 ((N,2) 概率, prediction, fallback_mask, latency_ms)。

    耗时口径（真实测量，不伪造）：
    - batch=1：每行记录该行 编码+前向+温度概率 的耗时，GPU 每条同步；
    - batch=2：按批次计时（批内编码+前向+温度概率+GPU 同步），批内每行
      记录同一个“所属批次总耗时”；不与 batch=1 的逐条口径混用比较。
    - option_order="average_current_reversed"：每条评论 current 与
      current_reversed 各前向一次（同一温度各自 softmax 后概率算术平均），
      计时段包含两次前向，其余口径不变。
    空/纯空白行走确定性回退（prob 0.5/0.5），latency=0，不调用模型。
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
                agent, chunk, temperature, max_len, head_max_len, batch_size
            )
        else:
            items, skipped = build_items(
                agent.tok, chunk, [1] * len(chunk), max_len, head_max_len
            )
            if len(items) != len(chunk):
                raise ValueError(
                    f"有评论无法编码（{skipped}），批内 {len(chunk)} 条仅 {len(items)} 条可用"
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
            batch_probs = apply_temperature(logits, temperature)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        probs[idx] = batch_probs
        latencies[idx] = elapsed_ms  # batch=1 即逐条耗时；batch=2 为批次口径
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
) -> dict:
    """完整离线预测流程：写提交格式 CSV + ``<output>.meta.json``，返回运行摘要。

    输出固定列 ``id,pred_label,confidence,latency_ms``；行序与输入 id 一致。
    id/pred_label/confidence 跨复跑一致；latency_ms 与 meta 耗时为真实测量。
    推理配置（``inference_option_order`` / ``decision_threshold``）从已保存的
    run config 读取（缺省 current / 0.5，行为与既有单次前向逐位一致），
    不要求 CLI 传入任何额外必填参数。
    """
    from .submission_io import build_meta, write_meta, write_submission

    if topic != 1:
        raise ValueError(f"当前只支持 --topic 1，得到 {topic}")
    if batch_size not in (1, 2):
        raise ValueError(f"batch_size 只允许 1 或 2，得到 {batch_size}")

    agent, run_config, temperature, load_seconds = load_run(model_dir, run_dir, device)
    option_order, decision_threshold = resolve_inference_options(run_config)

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
            "各前向一次（同一温度各自 softmax 后概率算术平均），耗时包含两次前向；"
            + latency_scope
        )
    return {
        "rows": len(out),
        "output": str(out_path),
        "meta": str(meta_path),
        "meta_content": meta,
        "temperature": temperature,
        "inference_option_order": option_order,
        "decision_threshold": decision_threshold,
        "empty_review_fallback_count": int(mask.sum()),
        "latency_scope": latency_scope,
    }
