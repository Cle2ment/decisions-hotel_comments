"""离线预测：CSV(id,review) -> CSV(id,prediction,confidence)。

prediction 取数据标签约定：1=正向，0=负向；confidence 为温度校准后
预测类别的概率。默认强制 HF_HUB_OFFLINE=1，只从本地快照与运行目录加载。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from .calibration import apply_temperature, load_temperature
from .modeling import load_agent, load_head
from .train import build_items, compute_logits

if TYPE_CHECKING:
    from laya.agent import Agent


def enable_offline() -> None:
    """在导入/加载模型前调用，禁止任何 Hub 网络访问。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def predict_reviews(
    agent,
    reviews: list[str],
    temperature: float,
    head_max_len: int,
    max_len: int,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """逐条（默认 batch=1）预测，返回 (预测标签 0/1, 校准后置信度)。"""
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
    probs = apply_temperature(logits, temperature)
    pred_idx = probs.argmax(axis=-1)
    return (pred_idx == 0).astype(int), probs.max(axis=-1)  # 选项0=positive→标签1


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


def predict_csv(
    model_dir: str | Path,
    run_dir: str | Path,
    input_csv: str | Path,
    output_csv: str | Path,
    device: str | None = None,
) -> dict:
    """完整离线预测流程，返回运行摘要。"""
    agent, run_config, temperature, load_seconds = load_run(model_dir, run_dir, device)

    df = pd.read_csv(input_csv)
    if not {"id", "review"} <= set(df.columns):
        raise ValueError(f"{input_csv} 必须包含 id,review 列，实际: {list(df.columns)}")

    t0 = time.perf_counter()
    preds, confs = predict_reviews(
        agent,
        df["review"].tolist(),
        temperature,
        head_max_len=run_config["head_max_len"],
        max_len=run_config["max_len"],
    )
    if agent.device.type == "cuda":
        torch.cuda.synchronize()
    infer_seconds = time.perf_counter() - t0

    out = pd.DataFrame(
        {"id": df["id"], "prediction": preds, "confidence": np.round(confs, 6)}
    )
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return {
        "rows": len(out),
        "output": str(out_path),
        "load_seconds": round(load_seconds, 2),
        "infer_seconds": round(infer_seconds, 2),
        "ms_per_row": round(infer_seconds / max(1, len(out)) * 1000, 1),
        "temperature": temperature,
    }
