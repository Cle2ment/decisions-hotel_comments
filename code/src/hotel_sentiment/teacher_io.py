"""课题一教师格式 I/O：官方输出 CSV、meta.json 的读写、合规校验与答案评分。

教师硬格式（见 ``data/topic1/README.md``）：
- 输入：UTF-8 / UTF-8-BOM CSV，固定 2 列 ``id,review``；
- 输出：固定 4 列 ``id,pred_label,confidence,latency_ms``，行序与输入 id 一致；
- 同目录 ``<output>.meta.json``，键固定为
  ``topic,num_samples,batch_size,device,model_load_sec,inference_sec,avg_inference_ms``。

指标一律调用 ``hotel_sentiment.metrics`` 的实现，本模块不复制任何公式。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import accuracy, compute_metrics
from .predict import read_prediction_input

#: 教师输出固定列（顺序固定）
TEACHER_OUTPUT_COLUMNS = ["id", "pred_label", "confidence", "latency_ms"]

#: meta.json 必需键
META_REQUIRED_KEYS = [
    "topic",
    "num_samples",
    "batch_size",
    "device",
    "model_load_sec",
    "inference_sec",
    "avg_inference_ms",
]

#: 教师输入/答案读取编码：utf-8-sig 同时兼容无 BOM 的 UTF-8
TEACHER_ENCODING = "utf-8-sig"

#: avg_inference_ms 与 inference_sec/num_samples*1000 的一致性容差（毫秒）
AVG_MS_TOLERANCE = 0.05


def read_teacher_input(path: str | Path) -> pd.DataFrame:
    """读取教师输入 CSV（id,review；UTF-8 或 UTF-8-BOM），复用统一输入边界校验。"""
    return read_prediction_input(path, encoding=TEACHER_ENCODING)


def read_teacher_output(path: str | Path) -> pd.DataFrame:
    """读取教师输出 CSV（UTF-8 或 UTF-8-BOM），不做合规判断。"""
    return pd.read_csv(path, encoding=TEACHER_ENCODING, keep_default_na=False)


def meta_path_for(output_csv: str | Path) -> Path:
    """``<output>.meta.json`` 的路径（与输出同目录、同主名追加 .meta.json）。"""
    out = Path(output_csv)
    return out.with_name(out.name + ".meta.json")


def build_meta(
    topic: int,
    num_samples: int,
    batch_size: int,
    device: str,
    model_load_sec: float,
    inference_sec: float,
) -> dict[str, Any]:
    """按教师固定键构造 meta dict；avg_inference_ms 由 inference_sec 推出，保证一致。"""
    inference_sec = round(float(inference_sec), 4)
    avg_ms = round(inference_sec / num_samples * 1000, 2) if num_samples > 0 else 0.0
    return {
        "topic": int(topic),
        "num_samples": int(num_samples),
        "batch_size": int(batch_size),
        "device": str(device),
        "model_load_sec": round(float(model_load_sec), 2),
        "inference_sec": inference_sec,
        "avg_inference_ms": avg_ms,
    }


def write_teacher_output(df: pd.DataFrame, output_csv: str | Path) -> Path:
    """按固定列顺序写教师输出 CSV（utf-8-sig，与官方样例一致）。"""
    missing = set(TEACHER_OUTPUT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"输出缺少列 {sorted(missing)}，要求 {TEACHER_OUTPUT_COLUMNS}")
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df[TEACHER_OUTPUT_COLUMNS].to_csv(out, index=False, encoding=TEACHER_ENCODING)
    return out


def write_meta(meta: dict[str, Any], output_csv: str | Path) -> Path:
    """把 meta 写到 ``<output>.meta.json``；只写教师固定键。"""
    extra = set(meta) - set(META_REQUIRED_KEYS)
    if extra:
        raise ValueError(f"meta 含固定键之外的字段: {sorted(extra)}")
    missing = set(META_REQUIRED_KEYS) - set(meta)
    if missing:
        raise ValueError(f"meta 缺少键: {sorted(missing)}")
    path = meta_path_for(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def validate_meta(meta: Any, num_rows: int, topic: int = 1) -> list[str]:
    """校验 meta dict 的键与一致性；返回错误列表（空 = 通过）。"""
    errors: list[str] = []
    if not isinstance(meta, dict):
        return [f"meta 不是 JSON 对象: {type(meta).__name__}"]
    missing = [k for k in META_REQUIRED_KEYS if k not in meta]
    if missing:
        return [f"meta 缺少键: {missing}"]
    if meta["topic"] != topic:
        errors.append(f"meta.topic={meta['topic']}，期望 {topic}")
    if meta["num_samples"] != num_rows:
        errors.append(f"meta.num_samples={meta['num_samples']}，输出行数 {num_rows}")
    if meta["batch_size"] not in (1, 2):
        errors.append(f"meta.batch_size={meta['batch_size']}，只允许 1 或 2")
    if not isinstance(meta["device"], str) or not meta["device"].strip():
        errors.append(f"meta.device 必须是非空字符串，得到 {meta['device']!r}")
    for key in ("model_load_sec", "inference_sec", "avg_inference_ms"):
        if not _is_number(meta[key]) or meta[key] < 0:
            errors.append(f"meta.{key} 必须是非负数值，得到 {meta[key]!r}")
    if not errors and num_rows > 0:
        expected_avg = meta["inference_sec"] / num_rows * 1000
        if abs(meta["avg_inference_ms"] - expected_avg) > AVG_MS_TOLERANCE:
            errors.append(
                f"meta.avg_inference_ms={meta['avg_inference_ms']} 与 "
                f"inference_sec/num_samples*1000={expected_avg:.4f} 不一致"
            )
    return errors


def validate_submission(
    input_csv: str | Path, submission_csv: str | Path, topic: int = 1
) -> dict[str, Any]:
    """校验单个提交是否 100% 符合教师格式；返回 {ok, errors, rows} 报告。"""
    errors: list[str] = []
    inp = read_teacher_input(input_csv)
    try:
        sub = read_teacher_output(submission_csv)
    except Exception as exc:  # noqa: BLE001 - 任何读取失败都是格式不合规
        return {"ok": False, "errors": [f"输出无法读取: {exc}"], "rows": 0}

    if list(sub.columns) != TEACHER_OUTPUT_COLUMNS:
        errors.append(
            f"输出列必须为 {TEACHER_OUTPUT_COLUMNS}（顺序固定），实际 {list(sub.columns)}"
        )
        return {"ok": False, "errors": errors, "rows": len(sub)}

    if len(sub) != len(inp):
        errors.append(f"行数 {len(sub)} 与输入 {len(inp)} 不一致")
    elif sub["id"].astype(str).tolist() != inp["id"].astype(str).tolist():
        errors.append("id 顺序与输入不一致")

    labels = pd.to_numeric(sub["pred_label"], errors="coerce")
    # 只接受数值恰好为 0 或 1：0.5/1.2 等不得被 astype(int) 截断误判为合法
    if labels.isna().any() or not labels.isin([0, 1]).all():
        errors.append("pred_label 必须为 0/1 整数")

    conf = pd.to_numeric(sub["confidence"], errors="coerce")
    if conf.isna().any():
        errors.append("confidence 必须为数值")
    elif not conf.between(0.0, 1.0).all():
        errors.append("confidence 必须位于 [0.0, 1.0]")

    lat = pd.to_numeric(sub["latency_ms"], errors="coerce")
    if lat.isna().any():
        errors.append("latency_ms 必须为数值")
    elif (lat < 0).any():
        errors.append("latency_ms 不能为负")

    meta_path = meta_path_for(submission_csv)
    if not meta_path.exists():
        errors.append(f"缺少 meta 文件: {meta_path}")
    else:
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"meta 无法解析: {exc}")
        else:
            errors.extend(validate_meta(meta, num_rows=len(sub), topic=topic))

    return {"ok": not errors, "errors": errors, "rows": len(sub)}


def prob_positive_from_pred_conf(pred_label, confidence) -> np.ndarray:
    """由教师输出的 (pred_label, confidence) 还原正类概率。

    口径：pred=1 → p=confidence；pred=0 → p=1-confidence。为保证
    ``metrics.predict_labels``（阈值 ``p>=0.5`` 判 1）的预测与 pred_label
    完全一致，对平局/异常行做钳制：
    - pred=0 且 1-conf >= 0.5（含 conf=0.5 平局）→ p 钳到 ``nextafter(0.5, 0)``，
      判 0；``max(p, 1-p)`` 经 round-to-even 恰为 0.5，ECE 置信度不变；
    - pred=1 且 conf < 0.5（不自洽提交）→ p 钳到 0.5，判 1。
    正常提交（confidence 为预测类概率，>=0.5）的还原值与置信度均不变；
    pred=1/conf=0.5 仍按阈值判 1。
    """
    pred = np.asarray(pred_label, dtype=int).ravel()
    conf = np.asarray(confidence, dtype=float).ravel()
    if pred.shape != conf.shape:
        raise ValueError("pred_label 与 confidence 形状不一致")
    bad = set(np.unique(pred).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"pred_label 只能为 0/1，发现: {sorted(bad)}")
    below_half = np.nextafter(0.5, 0.0)  # 最大且严格 <0.5 的 double
    p_pos = np.maximum(conf, 0.5)
    p_neg = np.minimum(1.0 - conf, below_half)
    return np.where(pred == 1, p_pos, p_neg)


def score_submission(
    answer_csv: str | Path, submission_csv: str | Path
) -> dict[str, Any]:
    """按教师答案评分：整体指标 + category/difficulty 分层 Accuracy。

    答案 CSV 需含 ``id,label``，分层需 ``category``/``difficulty`` 列；
    指标（Accuracy / Macro-F1 / 两类召回率 / 15 箱 ECE）一律来自
    ``hotel_sentiment.metrics.compute_metrics``。
    """
    ans = pd.read_csv(answer_csv, encoding=TEACHER_ENCODING, keep_default_na=False)
    required = {"id", "label"}
    if not required <= set(ans.columns):
        raise ValueError(f"{answer_csv} 缺少列 {sorted(required - set(ans.columns))}")
    sub = read_teacher_output(submission_csv)
    missing_cols = set(TEACHER_OUTPUT_COLUMNS) - set(sub.columns)
    if missing_cols:
        raise ValueError(f"提交缺少列 {sorted(missing_cols)}")

    ans["id"] = ans["id"].astype(str)
    sub["id"] = sub["id"].astype(str)
    if ans["id"].tolist() != sub["id"].tolist():
        if set(ans["id"]) != set(sub["id"]) or sub["id"].duplicated().any():
            raise ValueError("提交 id 集合与答案不一致，无法评分")
        # 按答案 id 顺序重排提交（merge 保持左表顺序）
        sub = ans[["id"]].merge(sub, on="id", how="left", sort=False)

    y_true = ans["label"].astype(int).tolist()
    prob_pos = prob_positive_from_pred_conf(sub["pred_label"], sub["confidence"])
    latency = pd.to_numeric(sub["latency_ms"], errors="raise").to_numpy(dtype=float)
    result: dict[str, Any] = compute_metrics(y_true, prob_pos, latency_ms=latency)

    strata: dict[str, dict[str, dict[str, Any]]] = {}
    pred = (prob_pos >= 0.5).astype(int)
    y = np.asarray(y_true, dtype=int)
    for col in ("category", "difficulty"):
        if col not in ans.columns:
            continue
        table: dict[str, dict[str, Any]] = {}
        for value in sorted(ans[col].astype(str).unique()):
            mask = (ans[col].astype(str) == value).to_numpy()
            table[value] = {
                "n_samples": int(mask.sum()),
                "accuracy": accuracy(y[mask], pred[mask]),
            }
        strata[col] = table
    if strata:
        result["stratified_accuracy"] = strata
    return result
