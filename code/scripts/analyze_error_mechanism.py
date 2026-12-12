"""假阳性错误机制描述性 clause occlusion 分析（只读分析，不改模型/阈值）。

对象：最终融合版（artifacts/final/laya）在内部留出集 test 上的全部假阳性
（label=0 且 prediction=1，来自 evaluation/test_predictions.csv）。对这些
案例逐条构造文本变体并用生产同口径推理（离线加载、FP32、双顺序
average_current_reversed、confidence_fallback 融合 + direction_isotonic
校准、batch=1、decision_threshold 取 run config）重新预测，记录
prob_positive / prediction / 是否翻为正确负类 / 概率变化。

变体（全部由确定性字符串规则构造，属透明启发式，非人工金标）：
- ``original``：原文（同时用于复核本脚本推理口径可复现记录的 FP 预测）；
- ``drop_positive``：删除正向线索计数最多的分句（无命中则 N/A）；
- ``keep_positive_only``：只保留该分句（同上 N/A）；
- ``drop_adversative_tail``：删除转折后末段（最后一个转折标记含标记本身
  到文末；无转折则 N/A）；
- ``keep_adversative_tail_only``：只保留转折后末段（同上 N/A）。

分句规则：按 。！？；!?;…，, 切分，标点保留在分句尾部；纯空白尾段丢弃。
正向/负向线索词为固定清单（见 POSITIVE_CUES / NEGATIVE_CUES）；负向线索
词不参与变体选择，仅作转折末段内容的描述性审计。

汇总指标（分母只含可构造该变体的案例，N/A 案例单列）：
- 删肯定句翻负率 / 仅留肯定句仍正率 / 删转折末段翻负率 / 仅留末段翻负率，
  外加各变体 prob_positive 相对复测原文的平均变化。

边界与限制（必须随产物一起阅读）：
- 本脚本为只读描述性分析：不修改模型、阈值或任何训练/校准产物；CLI 不
  暴露 threshold/精度等推理开关（推理口径全部取自 run config）；
- 结论仅描述这批 44 个假阳性在该套文本变体下的行为，不外推为普遍规律，
  不构成因果结论；
- 预测必须复现记录的 FP 预测（prediction 逐一一致），否则直接报错退出。

用法::

    uv run python scripts/analyze_error_mechanism.py [--device cuda]
    uv run python scripts/analyze_error_mechanism.py --figure-only

输出到 artifacts/report_assets/mechanism/：mechanism_summary.json、
mechanism_cases.json、mechanism_cases.csv、mechanism_summary.png（+
同名 PDF 矢量）、README.md。--figure-only 不加载模型，仅用已有
mechanism_summary.json / mechanism_cases.csv 重绘汇总图。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import predict_labels  # src 路径需先插入（见上，E402 未启用）

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PREDICTIONS = (
    ROOT / "artifacts" / "final" / "laya" / "evaluation" / "test_predictions.csv"
)
DEFAULT_RUN_DIR = ROOT / "artifacts" / "final" / "laya"
DEFAULT_CACHE_DIR = ROOT / "artifacts" / "hf_cache"
DEFAULT_OUT = ROOT / "artifacts" / "report_assets" / "mechanism"

#: 正向线索词（分句内按出现次数计数，用于选"最强正向分句"）。
POSITIVE_CUES: tuple[str, ...] = (
    "不错",
    "很好",
    "满意",
    "推荐",
    "干净",
    "舒适",
    "方便",
    "热情",
    "周到",
    "宽敞",
    "整洁",
    "值得",
    "挺好",
    "好评",
)

#: 负向线索词（不参与变体选择，仅对转折末段做描述性审计）。
NEGATIVE_CUES: tuple[str, ...] = (
    "太差",
    "很差",
    "不满",
    "失望",
    "脏",
    "吵",
    "旧",
    "霉",
    "烂",
    "投诉",
    "糟糕",
    "再也不",
    "不值",
    "差劲",
    "恶劣",
    "难受",
)

#: 转折标记（在 analysis.py 基础上补"可是"；取全文最后一个标记定位末段）。
ADVERSATIVE_MARKERS: tuple[str, ...] = ("但是", "可是", "然而", "不过", "却", "但")

#: 分句分隔标点（保留在分句尾部）。
CLAUSE_SEPARATORS = "。！？；!?;…，,"

VARIANT_ORIGINAL = "original"
VARIANT_DROP_POSITIVE = "drop_positive"
VARIANT_KEEP_POSITIVE_ONLY = "keep_positive_only"
VARIANT_DROP_ADVERSATIVE_TAIL = "drop_adversative_tail"
VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY = "keep_adversative_tail_only"

#: 变体汇总顺序（original 之外按此顺序出现在产物中）。
OCCLUSION_VARIANTS: tuple[str, ...] = (
    VARIANT_DROP_POSITIVE,
    VARIANT_KEEP_POSITIVE_ONLY,
    VARIANT_DROP_ADVERSATIVE_TAIL,
    VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY,
)

#: 复测原文与记录 prob_positive 的差异告警阈值（预测不一致则直接失败）。
RECHECK_PROB_TOLERANCE = 1e-4

#: PredictFn：输入变体文本列表，返回与输入等长的 prob_positive 数组
#: （GPU 实现为生产推理口径的薄适配，测试注入 mock）。
PredictFn = Callable[[Sequence[str]], np.ndarray]

DESCRIPTIVE_NOTE = (
    "本分析为最终融合模型在内部留出集假阳性上的描述性 clause occlusion："
    "线索词与分句规则是透明启发式（非人工金标），只刻画这批案例在这些文本"
    "变体下的行为变化，不构成因果结论，不外推为普遍规律，也不用于调整模型"
    "或阈值。"
)


# ---------------------------------------------------------------------------
# 纯文本逻辑：分句 / 线索计数 / 转折定位 / 变体构造
# ---------------------------------------------------------------------------


def split_clauses(text: str) -> list[str]:
    """按分句标点切分，标点保留在分句尾部；纯空白分句丢弃。

    尾部无标点的残段（strip 非空）保留为最后一个分句，因此除纯空白段外
    ``"".join(split_clauses(text)) == text``。
    """
    clauses: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in CLAUSE_SEPARATORS:
            clauses.append("".join(buf))
            buf = []
    tail = "".join(buf)
    if tail.strip():
        clauses.append(tail)
    return [c for c in clauses if c.strip()]


def count_cues(text: str, cues: Sequence[str]) -> int:
    """线索词出现总次数（按子串计数，可重叠跨词不计）。"""
    return sum(text.count(cue) for cue in cues)


def strongest_positive_clause(clauses: Sequence[str]) -> int | None:
    """正向线索计数最多的分句下标；并列取最早；无任何命中返回 None。"""
    best_idx: int | None = None
    best_count = 0
    for i, clause in enumerate(clauses):
        hits = count_cues(clause, POSITIVE_CUES)
        if hits > best_count:
            best_idx, best_count = i, hits
    return best_idx


def find_last_adversative(text: str) -> tuple[int, int, str] | None:
    """定位全文最后一个转折标记，返回 (start, end, marker)；无转折返回 None。

    同位置长短标记重叠时保留更长 span（"但是" 优先于其中的 "但"）；
    "最后" 按结束位置（其次开始位置）最靠后判定。
    """
    spans: list[tuple[int, int]] = []
    for marker in ADVERSATIVE_MARKERS:
        pos = 0
        while True:
            idx = text.find(marker, pos)
            if idx < 0:
                break
            spans.append((idx, idx + len(marker)))
            pos = idx + 1
    # 去掉被其他 span 完全覆盖的短 span（如 "但是" 内的 "但"）
    spans = [
        (s, e)
        for s, e in spans
        if not any(s0 <= s and e <= e0 and (s0, e0) != (s, e) for s0, e0 in spans)
    ]
    if not spans:
        return None
    start, end = max(spans, key=lambda span: (span[1], span[0]))
    return start, end, text[start:end]


def adversative_tail(text: str) -> str | None:
    """转折后末段：最后一个转折标记（含标记本身）到文末；无转折返回 None。

    与删除该段后的前缀 ``text[:start]`` 互为精确补集。
    """
    span = find_last_adversative(text)
    if span is None:
        return None
    return text[span[0] :]


def drop_substring(text: str, sub: str) -> str:
    """删除 text 中第一次出现的 sub（变体构造要求 sub 必须是 text 子串）。"""
    idx = text.find(sub)
    if idx < 0:
        raise ValueError(f"子串不在原文中: {sub!r}")
    return text[:idx] + text[idx + len(sub) :]


@dataclass(frozen=True)
class MechanismCase:
    """一个假阳性案例及其全部文本变体（None = 该变体 N/A）。"""

    case_index: int
    id: str
    review: str
    label: int
    recorded_prob_positive: float
    recorded_prediction: int
    positive_clause: str | None
    drop_positive: str | None
    keep_positive_only: str | None
    adversative_tail: str | None
    drop_adversative_tail: str | None
    keep_adversative_tail_only: str | None

    @property
    def has_positive_clause(self) -> bool:
        return self.positive_clause is not None

    @property
    def has_adversative(self) -> bool:
        return self.adversative_tail is not None


def build_mechanism_case(
    case_index: int,
    case_id: str,
    review: str,
    label: int,
    recorded_prob_positive: float,
    recorded_prediction: int,
) -> MechanismCase:
    """由原文构造全部变体；正向最强分句与转折后末段各可能为 N/A（None）。"""
    clauses = split_clauses(review)
    pos_idx = strongest_positive_clause(clauses)
    if pos_idx is None:
        positive_clause = drop_pos = keep_pos = None
    else:
        positive_clause = clauses[pos_idx]
        drop_pos = "".join(c for j, c in enumerate(clauses) if j != pos_idx)
        keep_pos = positive_clause
    tail = adversative_tail(review)
    if tail is None:
        drop_tail = keep_tail = None
    else:
        drop_tail = drop_substring(review, tail)
        keep_tail = tail
    return MechanismCase(
        case_index=case_index,
        id=case_id,
        review=review,
        label=int(label),
        recorded_prob_positive=float(recorded_prob_positive),
        recorded_prediction=int(recorded_prediction),
        positive_clause=positive_clause,
        drop_positive=drop_pos,
        keep_positive_only=keep_pos,
        adversative_tail=tail,
        drop_adversative_tail=drop_tail,
        keep_adversative_tail_only=keep_tail,
    )


def load_false_positive_cases(predictions_csv: str | Path) -> list[MechanismCase]:
    """读取预测 CSV 并筛选全部假阳性（label=0 且 prediction=1）。

    无假阳性或缺必需列时抛 ValueError；案例 label 恒为 0（FP 定义）。
    """
    df = pd.read_csv(
        predictions_csv, dtype={"id": str}, keep_default_na=False, encoding="utf-8-sig"
    )
    required = {"id", "review", "label", "prob_positive", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{predictions_csv} 缺少列 {sorted(missing)}")
    fp = df[(df["label"] == 0) & (df["prediction"] == 1)]
    if fp.empty:
        raise ValueError(f"{predictions_csv} 中没有假阳性（label=0 且 prediction=1）")
    cases = [
        build_mechanism_case(
            case_index=i,
            case_id=str(row.id),
            review=str(row.review),
            label=int(row.label),
            recorded_prob_positive=float(row.prob_positive),
            recorded_prediction=int(row.prediction),
        )
        for i, row in enumerate(fp.itertuples(index=False))
    ]
    if any(case.label != 0 for case in cases):
        raise ValueError("假阳性案例 label 必须为 0")  # 防御式：筛选已保证
    return cases


# ---------------------------------------------------------------------------
# 预测与聚合（predict_fn 可注入 mock，不强制 GPU）
# ---------------------------------------------------------------------------


def run_mechanism(
    cases: Sequence[MechanismCase], predict_fn: PredictFn, threshold: float
) -> list[dict]:
    """对全部案例的 original + 可构造变体预测，返回逐行结果（case 内定序）。

    prediction 由 ``metrics.predict_labels(probs, threshold)`` 判定（与生产
    口径一致）；prob_change 以本脚本复测的原文概率为基准（original 行为 0）。
    """
    texts: list[str] = []
    keys: list[tuple[int, str]] = []
    for case in cases:
        texts.append(case.review)
        keys.append((case.case_index, VARIANT_ORIGINAL))
        for name in OCCLUSION_VARIANTS:
            variant_text = getattr(case, name)
            if variant_text is not None:
                texts.append(variant_text)
                keys.append((case.case_index, name))
    probs = np.asarray(predict_fn(texts), dtype=float).ravel()
    if probs.shape[0] != len(texts):
        raise ValueError(f"predict_fn 返回 {probs.shape[0]} 条，期望 {len(texts)}")
    preds = predict_labels(probs, threshold)
    original_prob = {
        ci: float(p)
        for (ci, name), p in zip(keys, probs, strict=True)
        if name == VARIANT_ORIGINAL
    }
    case_by_index = {case.case_index: case for case in cases}
    text_by_key = dict(zip(keys, texts, strict=True))
    rows: list[dict] = []
    for (ci, name), p, pred in zip(keys, probs, preds, strict=True):
        case = case_by_index[ci]
        focus = ""
        if name in (VARIANT_DROP_POSITIVE, VARIANT_KEEP_POSITIVE_ONLY):
            focus = case.positive_clause or ""
        elif name in (
            VARIANT_DROP_ADVERSATIVE_TAIL,
            VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY,
        ):
            focus = case.adversative_tail or ""
        rows.append(
            {
                "case_index": ci,
                "case_id": case.id,
                "variant": name,
                "text": text_by_key[(ci, name)],
                "focus_text": focus,
                "prob_positive": round(float(p), 6),
                "prediction": int(pred),
                "prediction_correct": int(pred == case.label),
                "original_prob_positive": round(original_prob[ci], 6),
                "prob_change": round(float(p) - original_prob[ci], 6),
                "recorded_prob_positive": round(case.recorded_prob_positive, 6),
            }
        )
    return rows


def aggregate_variant(rows: Sequence[dict], n_cases: int, variant: str) -> dict:
    """单变体汇总：分母只含可构造该变体的案例（N/A 单列），比率保留 6 位。"""
    sel = [r for r in rows if r["variant"] == variant]
    n_applicable = len(sel)
    n_flipped = sum(int(r["prediction_correct"]) for r in sel)
    n_still_positive = n_applicable - n_flipped
    changes = [float(r["prob_change"]) for r in sel]
    rate = round(n_flipped / n_applicable, 6) if n_applicable else None
    still_rate = round(n_still_positive / n_applicable, 6) if n_applicable else None
    return {
        "variant": variant,
        "n_applicable": n_applicable,
        "n_na": n_cases - n_applicable,
        "n_flipped_to_correct": n_flipped,
        "n_still_positive": n_still_positive,
        "flip_to_negative_rate": rate,
        "still_positive_rate": still_rate,
        "mean_prob_change": round(float(np.mean(changes)), 6) if changes else None,
        "min_prob_change": round(min(changes), 6) if changes else None,
        "max_prob_change": round(max(changes), 6) if changes else None,
        "flip_case_ids": [r["case_id"] for r in sel if r["prediction_correct"]],
    }


def build_key_metrics(variant_stats: dict[str, dict]) -> list[dict]:
    """任务要求的四个汇总指标（含中文展示名与命中数；无适用案例时 value=None）。"""
    dp = variant_stats[VARIANT_DROP_POSITIVE]
    kp = variant_stats[VARIANT_KEEP_POSITIVE_ONLY]
    dt = variant_stats[VARIANT_DROP_ADVERSATIVE_TAIL]
    kt = variant_stats[VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY]
    return [
        {
            "key": "drop_positive_flip_to_negative_rate",
            "display": "删肯定句翻负率",
            "value": dp["flip_to_negative_rate"],
            "hit_count": dp["n_flipped_to_correct"],
            "n_applicable": dp["n_applicable"],
            "n_na": dp["n_na"],
        },
        {
            "key": "keep_positive_only_still_positive_rate",
            "display": "仅留肯定句仍正率",
            "value": kp["still_positive_rate"],
            "hit_count": kp["n_still_positive"],
            "n_applicable": kp["n_applicable"],
            "n_na": kp["n_na"],
        },
        {
            "key": "drop_adversative_tail_flip_to_negative_rate",
            "display": "删转折末段翻负率",
            "value": dt["flip_to_negative_rate"],
            "hit_count": dt["n_flipped_to_correct"],
            "n_applicable": dt["n_applicable"],
            "n_na": dt["n_na"],
        },
        {
            "key": "keep_adversative_tail_only_flip_to_negative_rate",
            "display": "仅留末段翻负率",
            "value": kt["flip_to_negative_rate"],
            "hit_count": kt["n_flipped_to_correct"],
            "n_applicable": kt["n_applicable"],
            "n_na": kt["n_na"],
        },
    ]


def verify_original_reproduction(
    rows: Sequence[dict], cases: Sequence[MechanismCase]
) -> dict:
    """复核：复测原文的 prediction 与 prob 应与记录的 FP 结果一致。

    prediction 不一致属于口径错误（分析的不再是"最终融合版的 FP"），
    由调用方直接失败；prob 差异超过 RECHECK_PROB_TOLERANCE 仅告警并记录。
    """
    by_index = {r["case_index"]: r for r in rows if r["variant"] == VARIANT_ORIGINAL}
    mismatch_ids: list[str] = []
    max_diff = 0.0
    for case in cases:
        row = by_index[case.case_index]
        if int(row["prediction"]) != case.recorded_prediction:
            mismatch_ids.append(case.id)
        max_diff = max(
            max_diff,
            abs(float(row["prob_positive"]) - case.recorded_prob_positive),
        )
    return {
        "n_cases": len(cases),
        "n_prediction_match": len(cases) - len(mismatch_ids),
        "mismatch_case_ids": mismatch_ids,
        "max_abs_prob_diff": round(max_diff, 6),
        "prob_tolerance": RECHECK_PROB_TOLERANCE,
        "within_tolerance": max_diff <= RECHECK_PROB_TOLERANCE,
    }


def build_coverage(cases: Sequence[MechanismCase]) -> dict:
    """变体覆盖率描述：可构造正向分句 / 转折末段的案例数（含两者/皆无）。"""
    n_pos = sum(c.has_positive_clause for c in cases)
    n_adv = sum(c.has_adversative for c in cases)
    n_both = sum(c.has_positive_clause and c.has_adversative for c in cases)
    n_neither = sum(not c.has_positive_clause and not c.has_adversative for c in cases)
    return {
        "n_cases": len(cases),
        "n_with_positive_clause": n_pos,
        "n_with_adversative_tail": n_adv,
        "n_with_both": n_both,
        "n_with_neither": n_neither,
    }


def select_flip_examples(rows: Sequence[dict], k: int = 4) -> dict[str, list[dict]]:
    """每个删除类变体取至多 k 个真实翻负案例（README 展示用，全文见 CSV）。"""
    examples: dict[str, list[dict]] = {}
    for variant in (VARIANT_DROP_POSITIVE, VARIANT_DROP_ADVERSATIVE_TAIL):
        flipped = [
            r for r in rows if r["variant"] == variant and r["prediction_correct"]
        ]
        examples[variant] = [
            {
                "case_id": r["case_id"],
                "original_prob_positive": r["original_prob_positive"],
                "prob_positive": r["prob_positive"],
                "prob_change": r["prob_change"],
                "focus_text": r["focus_text"],
            }
            for r in flipped[:k]
        ]
    return examples


# ---------------------------------------------------------------------------
# GPU 推理适配（生产同口径：离线 + FP32 + 双顺序 + fusion + batch=1）
# ---------------------------------------------------------------------------


def build_gpu_predict_fn(
    run_dir: str | Path,
    cache_dir: str | Path,
    device: str | None,
    repo_root: str | Path = ROOT,
    online: bool = False,
) -> tuple[PredictFn, float, dict]:
    """加载最终融合 run 并返回 (predict_fn, decision_threshold, 元信息)。

    完全复用生产推理路径（predict.load_run / predict_with_fallback_timed /
    fusion.load_fused_baseline），不实现第二套推理；precision 由 run config
    决定（缺省 FP32 highest，本脚本不提供 TF32 开关）。
    """
    import predict as predict_mod
    from fusion import fusion_metadata, load_fused_baseline
    from modeling import snapshot_dir

    if not online:
        predict_mod.enable_offline()
    snap = snapshot_dir(cache_dir)
    if not snap.exists():
        raise FileNotFoundError(f"本地模型快照不存在: {snap}（离线模式不下载）")
    agent, run_config, temperature, load_seconds = predict_mod.load_run(
        snap, run_dir, device
    )
    option_order, threshold = predict_mod.resolve_inference_options(run_config)
    if predict_mod.resolve_allow_tf32(run_config):
        predict_mod.enable_tf32()
    load_seconds += predict_mod.warmup_agent(agent, run_config, temperature)
    fusion = load_fused_baseline(run_config, repo_root=repo_root)
    max_len = int(run_config["max_len"])
    head_max_len = int(run_config["head_max_len"])
    allow_tf32 = predict_mod.resolve_allow_tf32(run_config)

    def predict_fn(texts: Sequence[str]) -> np.ndarray:
        probs, _preds, _mask, _lat = predict_mod.predict_with_fallback_timed(
            agent,
            list(texts),
            temperature,
            head_max_len=head_max_len,
            max_len=max_len,
            batch_size=1,
            option_order=option_order,
            decision_threshold=threshold,
            fusion=fusion,
        )
        return probs[:, 0]

    meta = {
        "run_dir": str(run_dir),
        "model_snapshot": str(snap),
        "revision": run_config.get("revision"),
        "device": str(agent.device),
        "temperature": round(float(temperature), 6),
        "load_seconds": round(load_seconds, 3),
        "inference_option_order": option_order,
        "decision_threshold": float(threshold),
        "precision": "tf32" if allow_tf32 else "fp32",
        "batch_size": 1,
        "offline": not online,
        "fusion": fusion_metadata(fusion.config if fusion is not None else None),
    }
    return predict_fn, threshold, meta


# ---------------------------------------------------------------------------
# 产物：summary / CSV / JSON / 图 / README
# ---------------------------------------------------------------------------


def build_summary(
    args: argparse.Namespace,
    cases: Sequence[MechanismCase],
    rows: Sequence[dict],
    recheck: dict,
    infer_meta: dict,
) -> dict:
    """汇总 JSON：口径、覆盖率、逐变体统计、四个关键指标与复现复核。"""
    variant_stats = {
        variant: aggregate_variant(rows, len(cases), variant)
        for variant in OCCLUSION_VARIANTS
    }
    return {
        "analysis": "clause_occlusion_false_positive_mechanism",
        "descriptive_note": DESCRIPTIVE_NOTE,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "predictions_csv": str(args.predictions),
            "run_dir": str(args.run_dir),
            "model_snapshot": infer_meta["model_snapshot"],
            "revision": infer_meta["revision"],
        },
        "inference": infer_meta,
        "n_false_positives": len(cases),
        "coverage": build_coverage(cases),
        "cue_words": {
            "positive": list(POSITIVE_CUES),
            "negative_audit_only": list(NEGATIVE_CUES),
            "adversative_markers": list(ADVERSATIVE_MARKERS),
        },
        "clause_rule": f"按 {''.join(CLAUSE_SEPARATORS)} 切分，标点保留在分句尾部",
        "variant_definitions": {
            VARIANT_ORIGINAL: "原文（复现生产口径预测）",
            VARIANT_DROP_POSITIVE: "删除正向线索计数最多的分句（无命中 N/A）",
            VARIANT_KEEP_POSITIVE_ONLY: "只保留该最强正向分句（无命中 N/A）",
            VARIANT_DROP_ADVERSATIVE_TAIL: "删除最后一个转折标记（含）到文末（无转折 N/A）",
            VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY: "只保留转折后末段（无转折 N/A）",
        },
        "original_recheck": recheck,
        "variant_stats": variant_stats,
        "key_metrics": build_key_metrics(variant_stats),
    }


def build_cases_payload(cases: Sequence[MechanismCase], rows: Sequence[dict]) -> dict:
    """逐案例 JSON：变体文本与预测、焦点片段、线索审计计数。"""
    rows_by_case: dict[int, dict[str, dict]] = {}
    for r in rows:
        rows_by_case.setdefault(r["case_index"], {})[r["variant"]] = r
    payload = []
    for case in cases:
        case_rows = rows_by_case[case.case_index]
        variants = {}
        for name in (VARIANT_ORIGINAL, *OCCLUSION_VARIANTS):
            row = case_rows.get(name)
            if row is None:
                variants[name] = None  # N/A：未构造，无预测
            else:
                variants[name] = {
                    "text": row["text"],
                    "prob_positive": row["prob_positive"],
                    "prediction": row["prediction"],
                    "prediction_correct": row["prediction_correct"],
                    "prob_change": row["prob_change"],
                }
        payload.append(
            {
                "case_index": case.case_index,
                "id": case.id,
                "label": case.label,
                "recorded_prob_positive": round(case.recorded_prob_positive, 6),
                "recorded_prediction": case.recorded_prediction,
                "positive_clause": case.positive_clause,
                "positive_clause_cue_hits": (
                    count_cues(case.positive_clause, POSITIVE_CUES)
                    if case.positive_clause is not None
                    else None
                ),
                "adversative_tail": case.adversative_tail,
                "adversative_tail_negative_cue_hits": (
                    count_cues(case.adversative_tail, NEGATIVE_CUES)
                    if case.adversative_tail is not None
                    else None
                ),
                "variants": variants,
            }
        )
    return {"descriptive_note": DESCRIPTIVE_NOTE, "cases": payload}


CASES_CSV_COLUMNS = (
    "case_index",
    "case_id",
    "variant",
    "text",
    "focus_text",
    "prob_positive",
    "prediction",
    "prediction_correct",
    "original_prob_positive",
    "prob_change",
    "recorded_prob_positive",
)


def write_outputs(
    summary: dict,
    rows: Sequence[dict],
    cases_payload: dict,
    examples: dict[str, list[dict]],
    out_dir: str | Path,
) -> dict[str, Path]:
    """写 mechanism_summary.json / cases JSON+CSV / 汇总图 / README。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["summary"] = out / "mechanism_summary.json"
    paths["cases_json"] = out / "mechanism_cases.json"
    paths["cases_csv"] = out / "mechanism_cases.csv"
    paths["figure"] = out / "mechanism_summary.png"
    paths["readme"] = out / "README.md"
    _write_json(paths["summary"], summary)
    _write_json(paths["cases_json"], cases_payload)
    pd.DataFrame(
        [{k: r[k] for k in CASES_CSV_COLUMNS} for r in rows],
        columns=list(CASES_CSV_COLUMNS),
    ).to_csv(paths["cases_csv"], index=False, encoding="utf-8-sig")
    plot_mechanism_summary(summary, rows, paths["figure"])
    paths["readme"].write_text(build_readme(summary, examples), encoding="utf-8")
    return paths


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# --- 汇总图（matplotlib Agg；样式与导出口径集中在 src/visualization.py） ------
#
# 样式契约（集中定义于 src/visualization.py，本文件经其导入生效）：
# - REPORT_RCPARAMS：sans-serif 字体栈、svg.fonttype="none"、pdf.fonttype=42；
# - save_report_figure：.png（dpi=600 位图）+ .pdf（矢量）双格式导出；
# - run_panel_alignment_gate：内部调用 require_matplotlib_panel_alignment(
#   fig, tolerance_pt=1.5, ...)，多面板图导出前强制 1.5 pt 对齐审计。


def dumbbell_data(rows: Sequence[dict], variants: Sequence[str]) -> list[dict]:
    """逐案例 (原文概率, 各变体概率) 数据，按原文概率降序（图自上而下）。"""
    by_case: dict[int, dict] = {}
    for r in rows:
        entry = by_case.setdefault(r["case_index"], {"case_id": r["case_id"]})
        if r["variant"] == VARIANT_ORIGINAL:
            entry["original"] = float(r["prob_positive"])
        else:
            entry.setdefault("variants", {})[r["variant"]] = float(r["prob_positive"])
    data = [
        {
            "case_id": e["case_id"],
            "original": e["original"],
            "variants": {v: e.get("variants", {}).get(v) for v in variants},
        }
        for e in by_case.values()
    ]
    return sorted(data, key=lambda d: -d["original"])


#: key_metrics.key → 变体名（顶栏条形颜色与下方哑铃图变体配色一致）。
METRIC_VARIANT: dict[str, str] = {
    "drop_positive_flip_to_negative_rate": VARIANT_DROP_POSITIVE,
    "keep_positive_only_still_positive_rate": VARIANT_KEEP_POSITIVE_ONLY,
    "drop_adversative_tail_flip_to_negative_rate": VARIANT_DROP_ADVERSATIVE_TAIL,
    "keep_adversative_tail_only_flip_to_negative_rate": (
        VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY
    ),
}


def _figure_qa_dir(out_path: Path) -> Path:
    """figure 的 QA 目录：report_assets 子目录 → 上级 report_assets/qa；否则本地 qa/。"""
    fig_dir = out_path.parent
    if fig_dir.parent.name == "report_assets":
        return fig_dir.parent / "qa"
    return fig_dir / "qa"


def plot_mechanism_summary(summary: dict, rows: Sequence[dict], out_path: Path) -> None:
    """汇总图：a=四个关键比率；b/c=删除类与保留类变体逐案例概率哑铃图。

    证据角色：a 给出四个关键比率及其分母（命中率/适用数/N/A 单列）；
    b/c 逐案例展示原文→变体的 prob_positive 变化与 0.5 判定阈值的位置。
    同时导出 PNG（600 dpi）与同名 PDF（矢量）；导出前执行
    render-time panel alignment gate，审计 JSON/overlay 写入 report_assets/qa/。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from visualization import (
        REPORT_COLORS,
        VARIANT_COLORS,
        VARIANT_LABELS,
        VARIANT_MARKERS,
        apply_report_style,
        place_panel_labels,
        run_panel_alignment_gate,
        save_report_figure,
        style_axes,
    )

    apply_report_style()
    out_path = Path(out_path)
    ink = REPORT_COLORS["ink"]
    gray = REPORT_COLORS["gray"]

    fig = Figure(figsize=(12.8, 9.4), layout="constrained")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, height_ratios=(0.72, 1.75))
    ax_rates = fig.add_subplot(gs[0, :])
    fig.suptitle(
        f"最终融合模型 {summary['n_false_positives']} 个假阳性的 clause occlusion"
        "（描述性；分母只含可构造变体的案例，N/A 不进入分子分母）"
    )

    metrics = summary["key_metrics"]
    labels = [m["display"] for m in metrics]
    values = [m["value"] if m["value"] is not None else 0.0 for m in metrics]
    bar_colors = [
        VARIANT_COLORS.get(METRIC_VARIANT.get(m["key"], ""), REPORT_COLORS["blue"])
        for m in metrics
    ]
    bars = ax_rates.bar(labels, values, color=bar_colors, width=0.55)
    for bar, m in zip(bars, metrics, strict=True):
        text = "N/A" if m["value"] is None else f"{m['value'] * 100:.1f}%"
        ax_rates.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{text}（命中 {m['hit_count']}/{m['n_applicable']}，N/A {m['n_na']}）",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax_rates.set_ylim(0, 1.22)
    ax_rates.set_yticks((0.0, 0.25, 0.5, 0.75, 1.0))
    ax_rates.set_ylabel("比率")
    style_axes(ax_rates, grid_axis="y")

    panels = (
        (
            fig.add_subplot(gs[1, 0]),
            (VARIANT_DROP_POSITIVE, VARIANT_DROP_ADVERSATIVE_TAIL),
            "删除类变体",
        ),
        (
            fig.add_subplot(gs[1, 1]),
            (VARIANT_KEEP_POSITIVE_ONLY, VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY),
            "保留类变体",
        ),
    )
    all_variants = [v for _ax, vs, _t in panels for v in vs]
    data = dumbbell_data(rows, all_variants)
    for panel_index, (ax, variants, title) in enumerate(panels):
        ys = range(len(data))
        ax.axvline(0.5, color=gray, lw=0.9, ls="--", zorder=0.5)
        for variant in variants:
            color = VARIANT_COLORS[variant]
            for y, d in zip(ys, data, strict=True):
                prob = d["variants"].get(variant)
                if prob is None:
                    continue
                ax.plot(
                    [d["original"], prob],
                    [y, y],
                    color=color,
                    lw=1.0,
                    alpha=0.55,
                    zorder=1,
                )
                ax.scatter(
                    prob,
                    y,
                    s=18,
                    color=color,
                    marker=VARIANT_MARKERS[variant],
                    zorder=2,
                    linewidths=0,
                )
        for y, d in zip(ys, data, strict=True):
            ax.scatter(d["original"], y, s=16, color=ink, zorder=2.5)
        ax.set_yticks(list(ys))
        if panel_index == 0:
            ax.set_yticklabels([d["case_id"] for d in data], fontsize=6.5)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-1, len(data))
        ax.invert_yaxis()
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks((0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        ax.set_xlabel("prob_positive")
        ax.set_title(title)
        style_axes(ax, grid_axis="x")

    place_panel_labels(fig, {ax_rates: "a", panels[0][0]: "b", panels[1][0]: "c"})

    legend_handles = [
        Line2D(
            [],
            [],
            color="none",
            marker="o",
            ls="none",
            markerfacecolor=ink,
            markeredgecolor=ink,
            label=VARIANT_LABELS["original"],
        )
    ]
    legend_handles += [
        Line2D(
            [],
            [],
            color="none",
            marker=VARIANT_MARKERS[variant],
            ls="none",
            markerfacecolor=VARIANT_COLORS[variant],
            markeredgecolor=VARIANT_COLORS[variant],
            label=VARIANT_LABELS[variant],
        )
        for variant in (
            VARIANT_DROP_POSITIVE,
            VARIANT_DROP_ADVERSATIVE_TAIL,
            VARIANT_KEEP_POSITIVE_ONLY,
            VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY,
        )
    ]
    legend_handles.append(
        Line2D([], [], ls="--", lw=0.9, color=gray, label="判定阈值 0.5")
    )
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=6)

    run_panel_alignment_gate(
        fig,
        json_out=_figure_qa_dir(out_path) / "mechanism_summary.alignment.json",
        overlay_svg=_figure_qa_dir(out_path) / "mechanism_summary.alignment.svg",
    )
    save_report_figure(fig, out_path.with_suffix(""))
    fig.clear()


# --- README（数字全部来自 summary，不手工填写） -----------------------------


def _clip(text: str, limit: int = 48) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _fmt_rate(value: float | None) -> str:
    return "N/A（无适用案例）" if value is None else f"{value * 100:.1f}%"


def build_readme(summary: dict, examples: dict[str, list[dict]]) -> str:
    """由 summary + 翻转案例渲染说明文档；结论限定为描述性。"""
    cov = summary["coverage"]
    recheck = summary["original_recheck"]
    lines = [
        "# 假阳性错误机制：描述性 clause occlusion 分析",
        "",
        f"- 生成时间：{summary['generated_utc']}（UTC）",
        (
            "- 分析对象：最终融合版"
            f"（run dir `{summary['source']['run_dir']}`，revision "
            f"`{summary['source']['revision']}`）在内部留出集 test 上的全部假阳性"
            f"（label=0 且 prediction=1），共 {summary['n_false_positives']} 条；"
        ),
        f"- 数据来源：`{summary['source']['predictions_csv']}`；",
        (
            "- 推理口径：与生产完全一致（离线加载、FP32、双顺序 "
            f"`{summary['inference']['inference_option_order']}`、"
            "confidence_fallback 融合 + direction_isotonic 校准、batch=1、"
            f"decision_threshold={summary['inference']['decision_threshold']}）；"
        ),
        "- 只读分析：不改模型、不改阈值；CLI 不暴露任何推理开关。",
        "",
        "## 方法",
        "",
        f"- 分句规则：{summary['clause_rule']}；",
        "- 正向线索词：" + "、".join(summary["cue_words"]["positive"]) + "；",
        "- 负向线索词（仅审计转折末段内容，不参与变体选择）："
        + "、".join(summary["cue_words"]["negative_audit_only"])
        + "；",
        "- 变体定义：",
    ]
    for name, desc in summary["variant_definitions"].items():
        lines.append(f"  - `{name}`：{desc}")
    lines += [
        "",
        (
            f"- 覆盖率：{cov['n_with_positive_clause']}/{cov['n_cases']} "
            f"可构造正向最强分句，"
            f"{cov['n_with_adversative_tail']}/{cov['n_cases']} 存在转折后末段"
            f"（两者皆无 {cov['n_with_neither']} 条，皆有 {cov['n_with_both']} 条）；"
            "N/A 案例不进入对应指标的分子与分母。"
        ),
        (
            f"- 复现复核：复测原文 prediction 与记录一致的案例 "
            f"{recheck['n_prediction_match']}/{recheck['n_cases']}，"
            f"最大 |Δprob| = {recheck['max_abs_prob_diff']:.2e}"
            f"（容差 {recheck['prob_tolerance']:.0e}）。"
        ),
        "",
        "## 关键数字",
        "",
        "| 指标 | 数值 | 命中数 | 适用案例 | N/A |",
        "|---|---|---|---|---|",
    ]
    for m in summary["key_metrics"]:
        lines.append(
            f"| {m['display']} | {_fmt_rate(m['value'])} | {m['hit_count']} "
            f"| {m['n_applicable']} | {m['n_na']} |"
        )
    lines += [
        "",
        "各变体 prob_positive 相对复测原文的平均变化：",
        "",
        "| 变体 | 适用案例 | 平均 Δprob | 最小 | 最大 |",
        "|---|---|---|---|---|",
    ]
    for variant, stats in summary["variant_stats"].items():
        if stats["mean_prob_change"] is None:
            continue
        lines.append(
            f"| `{variant}` | {stats['n_applicable']} "
            f"| {stats['mean_prob_change']:+.4f} "
            f"| {stats['min_prob_change']:+.4f} "
            f"| {stats['max_prob_change']:+.4f} |"
        )
    lines += ["", "## 真实翻转案例（全文见 mechanism_cases.csv）", ""]
    for variant, title in (
        (VARIANT_DROP_POSITIVE, "删除最强正向分句后翻为负类（至多 4 例）"),
        (VARIANT_DROP_ADVERSATIVE_TAIL, "删除转折后末段后翻为负类（至多 4 例）"),
    ):
        lines.append(f"### {title}")
        listed = examples.get(variant) or []
        if not listed:
            lines.append("- 无")
        for ex in listed:
            lines.append(
                f"- **{ex['case_id']}**（prob_positive "
                f"{ex['original_prob_positive']:.3f} → {ex['prob_positive']:.3f}，"
                f"Δ={ex['prob_change']:+.3f}）：焦点片段「{_clip(ex['focus_text'])}」"
            )
        lines.append("")
    lines += [
        "## 局限与结论边界",
        "",
        f"- {summary['descriptive_note']}",
        "- 变体文本为确定性拼接产物，可能与自然评论存在差异（如残留的连接词）；",
        (
            "- 分句、线索词计数与「最后一个转折标记」均为启发式定义，边界情形"
            "（标记位于句尾、并列线索等）按固定规则处理，可在 CSV 中逐条审计；"
        ),
        "- 单一模型、单一数据集、单机 GPU 结果，不承诺跨环境逐位一致。",
        "",
        "## 产物清单与复现",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `mechanism_summary.json` | 口径、覆盖率、逐变体统计与四个关键指标 |",
        "| `mechanism_cases.json` | 逐案例变体文本与预测（含 N/A 标记） |",
        "| `mechanism_cases.csv` | 逐案例×变体扁平表（便于 Excel 审计） |",
        "| `mechanism_summary.png` | 关键指标与逐案例概率变化汇总图 |",
        "| `README.md` | 本说明文档 |",
        "",
        "```bash",
        "uv run python scripts/analyze_error_mechanism.py --device cuda",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI：只读参数（无 threshold/精度/模型开关，推理口径取自 run config）。"""
    parser = argparse.ArgumentParser(
        description="假阳性 clause occlusion 描述性分析（只读，不改模型/阈值）"
    )
    parser.add_argument("--predictions", default=str(DEFAULT_PREDICTIONS))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--device", default=None, help="cuda/cpu，默认自动")
    parser.add_argument(
        "--online", action="store_true", help="允许联网（默认完全离线）"
    )
    parser.add_argument(
        "--figure-only",
        action="store_true",
        help="不加载模型，只用 --out 下已有的 mechanism_summary.json + "
        "mechanism_cases.csv 重绘汇总图（PNG+PDF）",
    )
    return parser


def _figure_only(args: argparse.Namespace) -> int:
    """不加载模型：用已有 mechanism_summary.json / mechanism_cases.csv 重绘汇总图。"""
    out = Path(args.out)
    summary_path = out / "mechanism_summary.json"
    cases_csv = out / "mechanism_cases.csv"
    if not summary_path.exists() or not cases_csv.exists():
        print(
            f"--figure-only 需要已有产物 {summary_path} 与 {cases_csv}",
            file=sys.stderr,
        )
        return 2
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    df = pd.read_csv(cases_csv, dtype={"case_id": str}, keep_default_na=False)
    cols = ["case_index", "case_id", "variant", "prob_positive"]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{cases_csv} 缺少列: {sorted(missing)}")
    plot_mechanism_summary(
        summary, df[cols].to_dict("records"), out / "mechanism_summary.png"
    )
    print(f"已用现有产物重绘汇总图（PNG+PDF）: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.figure_only:
        try:
            return _figure_only(args)
        except (FileNotFoundError, ValueError) as exc:
            print(f"重绘失败: {exc}", file=sys.stderr)
            return 2
    try:
        cases = load_false_positive_cases(args.predictions)
    except (FileNotFoundError, ValueError) as exc:
        print(f"输入校验失败: {exc}", file=sys.stderr)
        return 2
    print(f"载入假阳性 {len(cases)} 条: {args.predictions}")

    try:
        predict_fn, threshold, infer_meta = build_gpu_predict_fn(
            args.run_dir,
            args.cache_dir,
            args.device,
            repo_root=ROOT,
            online=args.online,
        )
    except FileNotFoundError as exc:
        print(f"模型加载失败: {exc}", file=sys.stderr)
        return 2
    print(
        f"device={infer_meta['device']} precision={infer_meta['precision']} "
        f"order={infer_meta['inference_option_order']} "
        f"threshold={threshold} load={infer_meta['load_seconds']}s"
    )

    rows = run_mechanism(cases, predict_fn, threshold)
    recheck = verify_original_reproduction(rows, cases)
    if recheck["n_prediction_match"] != recheck["n_cases"]:
        print(
            "复现失败：以下案例的复测 prediction 与记录不一致，"
            f"分析对象不是最终融合版的 FP，终止: {recheck['mismatch_case_ids']}",
            file=sys.stderr,
        )
        return 2
    if not recheck["within_tolerance"]:
        print(
            f"警告：复测原文 prob 与记录最大差异 "
            f"{recheck['max_abs_prob_diff']:.2e} 超过容差 "
            f"{recheck['prob_tolerance']:.0e}（prediction 全部一致，继续）",
            file=sys.stderr,
        )

    summary = build_summary(args, cases, rows, recheck, infer_meta)
    examples = select_flip_examples(rows)
    paths = write_outputs(
        summary, rows, build_cases_payload(cases, rows), examples, args.out
    )

    for m in summary["key_metrics"]:
        value = "N/A" if m["value"] is None else f"{m['value'] * 100:.1f}%"
        print(
            f"{m['display']}: {value} (命中 {m['hit_count']}/{m['n_applicable']}, "
            f"N/A {m['n_na']})"
        )
    print(f"产物输出: {Path(args.out).resolve()}")
    print(f"逐文件: {', '.join(f'{k}={v.name}' for k, v in paths.items())}")
    print("MECHANISM OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
