"""否定／转折语言现象分片与失败案例分析（规则候选，非人工金标）。

口径与限制（重要）:

- 分片规则是**透明的字符串规则候选**：命中即标记，用于快速定位值得人工复查的
  样本子集；它们**不是**语言学上的人工标注，存在漏报（如隐含否定、语素变体）
  与误报（如 "无奈"、"不过" 作量词、"别" 作"别处"），结论必须结合
  ``failure_cases.csv`` 中 ``needs_review`` 状态人工确认，不得以规则命中数代替结论。
- 否定规则：不 / 没 / 没有 / 无 / 未 / 别 等单字或词，匹配前先遮蔽
  ``NEGATION_EXCLUSIONS`` 中的非否定惯用语（不错、不过、特别、别人、未来等）；
  转折规则：但 / 但是 / 然而 / 不过 / 却 等（转折匹配不遮蔽，"不过" 仍算转折）。
- 所有指标复用 ``hotel_sentiment.metrics.compute_metrics``，与基线/主模型同口径；
  分片样本过少（默认 < 30 或某类 support 为 0）时 ``sufficient_sample`` 置 False，
  指标仅作参考并在 ``notes`` 中明确标注。
- 本模块只读取预测 CSV（含逐条 label/prob/prediction），不接触原始数据划分，
  调用方负责保证输入来自 validation（禁止用 test 调整任何规则）。
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from hotel_sentiment.metrics import compute_metrics

# --- 规则定义（候选规则，非金标） -------------------------------------------------

NEGATION_MARKERS: tuple[str, ...] = (
    "没有",
    "不",
    "没",
    "无",
    "未",
    "别",
)

# 否定惯用语排除表：这些词虽含 不/没/无/别 等字，但通常不构成对评论对象的否定，
# 匹配否定标记前先用等长占位符遮蔽。仍是透明候选规则：表外惯用语（如 无奈→已含、
# 无限、莫非 等）可能漏遮蔽，遮蔽也可能误伤真实否定（如 "不是很好" 不受影响，
# 但假想 "不别墅" 类组合会被遮蔽），故所有命中仅供人工复查。
NEGATION_EXCLUSIONS: tuple[str, ...] = (
    "不错",
    "不过",
    "不但",
    "不仅",
    "不只",
    "不断",
    "不久",
    "特别",
    "别人",
    "别处",
    "别墅",
    "无奈",
    "无论",
    "未来",
)

_MASK = "〇"  # 单字占位符，等长替换避免影响其他匹配位置

CONTRAST_MARKERS: tuple[str, ...] = (
    "但是",
    "但",
    "然而",
    "不过",
    "却",
)

SLICES: tuple[str, ...] = ("negation", "contrast", "both", "plain")

# 分片样本量阈值：低于该值或缺少某一类样本时，指标标注为不可靠
MIN_SLICE_N = 30

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "review",
    "label",
    "prob_positive",
    "prediction",
    "confidence",
    "correct",
)

PREDICTION_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + (
    "negation",
    "contrast",
    "slice",
)

FAILURE_COLUMNS: tuple[str, ...] = (
    "id",
    "review",
    "label",
    "prediction",
    "prob_positive",
    "confidence",
    "negation",
    "contrast",
    "slice",
    "error_type",
    "reason_tag",
    "review_status",
)


# --- 规则标记 ---------------------------------------------------------------------


def mask_negation_exclusions(text: str) -> str:
    """遮蔽否定惯用语（等长替换），返回用于否定标记匹配的文本。"""
    for ex in NEGATION_EXCLUSIONS:
        if ex in text:
            text = text.replace(ex, _MASK * len(ex))
    return text


def mark_negation(text: str) -> bool:
    """候选否定标记：遮蔽惯用语后命中任一否定子串即 True（限制见模块 docstring）。"""
    masked = mask_negation_exclusions(text)
    return any(m in masked for m in NEGATION_MARKERS)


def mark_contrast(text: str) -> bool:
    """候选转折标记：命中任一转折子串即 True。"""
    return any(m in text for m in CONTRAST_MARKERS)


def assign_slice(text: str) -> str:
    """返回 negation / contrast / both / plain 四片之一。"""
    neg = mark_negation(text)
    con = mark_contrast(text)
    if neg and con:
        return "both"
    if neg:
        return "negation"
    if con:
        return "contrast"
    return "plain"


# --- 输入读取与校验 ---------------------------------------------------------------


@dataclass
class PredictionRow:
    id: str
    review: str
    label: int
    prob_positive: float
    prediction: int
    confidence: float
    correct: int

    @property
    def negation(self) -> bool:
        return mark_negation(self.review)

    @property
    def contrast(self) -> bool:
        return mark_contrast(self.review)

    @property
    def slice(self) -> str:
        return assign_slice(self.review)

    @property
    def error_type(self) -> str | None:
        """错误类型：false_positive / false_negative；预测正确时为 None。"""
        if self.prediction == self.label:
            return None
        return "false_positive" if self.prediction == 1 else "false_negative"


def load_predictions_csv(path: str | Path) -> list[PredictionRow]:
    """读取预测 CSV 并校验必需列、标签集合与概率范围。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"预测 CSV 不存在: {path}")
    rows: list[PredictionRow] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 无表头: {path}")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少必需列 {missing}: {path}")
        for lineno, raw in enumerate(reader, start=2):
            try:
                row = PredictionRow(
                    id=str(raw["id"]),
                    review=str(raw["review"]),
                    label=int(raw["label"]),
                    prob_positive=float(raw["prob_positive"]),
                    prediction=int(raw["prediction"]),
                    confidence=float(raw["confidence"]),
                    correct=int(raw["correct"]),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"第 {lineno} 行解析失败: {exc}") from exc
            if row.label not in (0, 1):
                raise ValueError(f"第 {lineno} 行 label 只能为 0/1: {row.label}")
            if row.prediction not in (0, 1):
                raise ValueError(
                    f"第 {lineno} 行 prediction 只能为 0/1: {row.prediction}"
                )
            if not 0.0 <= row.prob_positive <= 1.0:
                raise ValueError(
                    f"第 {lineno} 行 prob_positive 超出 [0,1]: {row.prob_positive}"
                )
            if not 0.0 <= row.confidence <= 1.0:
                raise ValueError(
                    f"第 {lineno} 行 confidence 超出 [0,1]: {row.confidence}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV 无数据行: {path}")
    return rows


# --- 分片指标 ---------------------------------------------------------------------


@dataclass
class SliceReport:
    """单个分片的指标汇总；``sufficient_sample`` 为 False 时指标仅供参考。"""

    slice: str
    n: int
    sufficient_sample: bool
    notes: list[str] = field(default_factory=list)
    accuracy: float | None = None
    macro_f1: float | None = None
    negative_recall: float | None = None
    positive_recall: float | None = None
    negative_support: int = 0
    positive_support: int = 0
    ece: float | None = None
    mean_confidence: float | None = None
    n_errors: int = 0

    def to_dict(self) -> dict:
        return {
            "slice": self.slice,
            "n": self.n,
            "sufficient_sample": self.sufficient_sample,
            "notes": self.notes,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "negative_recall": self.negative_recall,
            "positive_recall": self.positive_recall,
            "negative_support": self.negative_support,
            "positive_support": self.positive_support,
            "ece": self.ece,
            "mean_confidence": self.mean_confidence,
            "n_errors": self.n_errors,
        }


def summarize_slice(rows: list[PredictionRow], slice_name: str) -> SliceReport:
    """对分片内样本计算指标，样本不足时明确标注而不静默给数。"""
    n = len(rows)
    notes: list[str] = []
    if n == 0:
        return SliceReport(
            slice=slice_name,
            n=0,
            sufficient_sample=False,
            notes=["分片无样本，指标不可用"],
        )

    n_neg = sum(1 for r in rows if r.label == 0)
    n_pos = n - n_neg
    sufficient = True
    if n < MIN_SLICE_N:
        sufficient = False
        notes.append(f"样本量 {n} < {MIN_SLICE_N}，指标波动大，仅供参考")
    if n_neg == 0 or n_pos == 0:
        sufficient = False
        notes.append("缺少某一类样本，Macro-F1 / 分类召回不可比")

    rep = SliceReport(
        slice=slice_name,
        n=n,
        sufficient_sample=sufficient,
        notes=notes,
        negative_support=n_neg,
        positive_support=n_pos,
        mean_confidence=float(sum(r.confidence for r in rows) / n),
        n_errors=sum(1 for r in rows if r.correct == 0),
    )

    y = [r.label for r in rows]
    p = [r.prob_positive for r in rows]
    m = compute_metrics(y, p)
    rep.accuracy = m["accuracy"]
    rep.macro_f1 = m["macro_f1"]
    rep.negative_recall = m["negative_recall"]
    rep.positive_recall = m["positive_recall"]
    rep.ece = m["ece"]
    return rep


def summarize_all_slices(rows: list[PredictionRow]) -> dict[str, SliceReport]:
    """按四片汇总；附带 overall 全量行便于对照。"""
    result: dict[str, SliceReport] = {"overall": summarize_slice(rows, "overall")}
    for name in SLICES:
        result[name] = summarize_slice([r for r in rows if r.slice == name], name)
    return result


# --- 失败案例 ---------------------------------------------------------------------


def collect_failure_cases(rows: list[PredictionRow]) -> list[dict]:
    """收集预测错误样本，按置信度降序（高置信错误优先）。

    ``reason_tag`` 固定为 ``rule_candidate``（规则候选命中，需人工确认是否真因
    否定/转折导致），``review_status`` 固定为 ``needs_review``；不做任何自动归因。
    """
    cases = []
    for r in rows:
        err = r.error_type
        if err is None:
            continue
        cases.append(
            {
                "id": r.id,
                "review": r.review,
                "label": r.label,
                "prediction": r.prediction,
                "prob_positive": r.prob_positive,
                "confidence": r.confidence,
                "negation": int(r.negation),
                "contrast": int(r.contrast),
                "slice": r.slice,
                "error_type": err,
                "reason_tag": "rule_candidate",
                "review_status": "needs_review",
            }
        )
    cases.sort(key=lambda c: c["confidence"], reverse=True)
    return cases


# --- 输出 -------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: tuple[str, ...], dict_rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(dict_rows)


def write_outputs(
    rows: list[PredictionRow], out_dir: str | Path
) -> dict[str, SliceReport]:
    """写出 slice_metrics.json / slice_predictions.csv / failure_cases.csv。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    reports = summarize_all_slices(rows)

    pred_rows = []
    for r in rows:
        pred_rows.append(
            {
                "id": r.id,
                "review": r.review,
                "label": r.label,
                "prob_positive": r.prob_positive,
                "prediction": r.prediction,
                "confidence": r.confidence,
                "correct": r.correct,
                "negation": int(r.negation),
                "contrast": int(r.contrast),
                "slice": r.slice,
            }
        )
    _write_csv(out / "slice_predictions.csv", PREDICTION_COLUMNS, pred_rows)

    _write_csv(out / "failure_cases.csv", FAILURE_COLUMNS, collect_failure_cases(rows))

    payload = {
        "source_n": len(rows),
        "min_slice_n": MIN_SLICE_N,
        "rule_disclaimer": (
            "negation/contrast 为透明字符串规则候选（"
            f"negation={list(NEGATION_MARKERS)}, contrast={list(CONTRAST_MARKERS)}；"
            f"否定匹配前遮蔽惯用语 negation_exclusions={list(NEGATION_EXCLUSIONS)}），"
            "非人工标注，遮蔽表外仍可能有误报/漏报；failure_cases 中所有原因仅为 "
            "rule_candidate，需人工 needs_review 确认。"
        ),
        "slices": {name: rep.to_dict() for name, rep in reports.items()},
    }
    with (out / "slice_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return reports


def analyze_csv(csv_path: str | Path, out_dir: str | Path) -> dict[str, SliceReport]:
    """一步到位：读 CSV → 分片汇总 → 写产物，返回分片报告。"""
    rows = load_predictions_csv(csv_path)
    return write_outputs(rows, out_dir)
