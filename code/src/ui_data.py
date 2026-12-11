"""可视化前端数据层：从最终 artifacts 读取真实结果并转换为明确 schema。

边界（重要）：

- 所有指标、概率、耗时均读自最终实验产物（``artifacts/final/laya/...``、
  ``artifacts/data/audit.json``、``artifacts/external_audit/transfer_summary.json``），
  **不手填、不伪造任何数值**；本模块只做读取、逐行校验、筛选排序与图形数据
  转换，所有返回值均为可 JSON 序列化的纯数据。
- 一致性自检：从 test_predictions.csv 复算 Accuracy / Macro-F1 / 两类召回 /
  15 等宽箱 ECE / latency 汇总，与 test_metrics.json 逐项对比，结果写入
  ``build_analysis()["metrics_check"]``（概率指标容差 1e-6、latency 容差 1e-3；
  差异来自 CSV 6 位小数取整的浮点表示误差，非口径差异）。
- 逐行校验（``read_predictions_csv``）：label/prediction ∈ {0,1}、概率 ∈ [0,1]、
  prob_positive+prob_negative=1、confidence=预测类别概率、correct=(label==prediction)、
  prediction 与 0.5 阈值判定一致、latency ≥ 0、id 唯一 —— 保证展示层无伪造值。
- 否定／转折分片复用 ``analysis`` 的透明规则候选（非人工金标），与
  analyze_errors 同口径，仅供人工复查定位，不以关键词计数代替结论。
- 域外诊断（transfer_summary.json）独立成块，不并入内部留出集主指标。
- 路径全部基于 ``Path(__file__).resolve()`` 推导，不依赖当前工作目录。
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from analysis import (
    CONTRAST_MARKERS,
    NEGATION_EXCLUSIONS,
    NEGATION_MARKERS,
    PredictionRow,
    assign_slice,
    mark_contrast,
    mark_negation,
    summarize_all_slices,
)
from metrics import compute_metrics

#: 各接口返回结构版本号（前端按 schema 字段判断结构）。
OVERVIEW_SCHEMA = "hotel-ui/overview/v1"
PREDICTIONS_SCHEMA = "hotel-ui/predictions/v1"
ANALYSIS_SCHEMA = "hotel-ui/analysis/v1"
ANALYSIS_EXTERNAL_SCHEMA = "hotel-ui/external-diagnostic/v1"
PROVENANCE_SCHEMA = "hotel-ui/provenance/v1"

#: 标签显示名（与数据约定一致：1=正向，0=负向）。
LABEL_NAMES = {0: "负向", 1: "正向"}

# --- artifacts 相对路径（相对 artifacts 根目录） ---------------------------------

FINAL_DIR = Path("final/laya")
TEST_METRICS = FINAL_DIR / "evaluation" / "test_metrics.json"
TEST_PREDICTIONS = FINAL_DIR / "evaluation" / "test_predictions.csv"
RUN_CONFIG = FINAL_DIR / "config.json"
TEMPERATURE = FINAL_DIR / "temperature.json"
RUN_SUMMARY = FINAL_DIR / "summary.json"
FUSION_SUMMARY = FINAL_DIR / "fusion_summary.json"
DATA_AUDIT = Path("data/audit.json")
TRANSFER_SUMMARY = Path("external_audit/transfer_summary.json")

#: provenance / overview 中登记哈希血缘的全部产物文件。
TRACKED_FILES: tuple[tuple[str, Path], ...] = (
    ("test_metrics", TEST_METRICS),
    ("test_predictions", TEST_PREDICTIONS),
    ("run_config", RUN_CONFIG),
    ("run_temperature", TEMPERATURE),
    ("run_summary", RUN_SUMMARY),
    ("fusion_summary", FUSION_SUMMARY),
    ("data_audit", DATA_AUDIT),
    ("transfer_summary", TRANSFER_SUMMARY),
)

#: 预测 CSV 必需列（与 evaluate/final 产物列一致）。
PREDICTION_COLUMNS: tuple[str, ...] = (
    "id",
    "review",
    "label",
    "prob_negative",
    "prob_positive",
    "prediction",
    "confidence",
    "correct",
    "latency_ms",
)

#: 概率一致性容差：CSV 概率保留 6 位小数，最大取整误差 5e-7。
PROB_TOL = 1e-6
#: 复算 vs 上报的指标一致性容差。
PROB_METRIC_TOL = 1e-6
LATENCY_METRIC_TOL = 1e-3

#: predictions 排序字段白名单。
SORT_FIELDS: tuple[str, ...] = (
    "id",
    "confidence",
    "prob_positive",
    "latency_ms",
    "review_length",
    "label",
    "prediction",
)


# --- 路径解析 ---------------------------------------------------------------------


def repo_root() -> Path:
    """仓库根目录（code/src/ui_data.py → 上三级），不依赖当前工作目录。"""
    return Path(__file__).resolve().parents[2]


def default_artifacts_root() -> Path:
    """默认 artifacts 根目录：仓库根下的 ``artifacts/``。"""
    return repo_root() / "artifacts"


def _artifacts_root(artifacts_root: str | Path | None) -> Path:
    if artifacts_root is None:
        return default_artifacts_root()
    return Path(artifacts_root)


# --- 基础读取 ---------------------------------------------------------------------


def _load_json(path: Path) -> dict | None:
    """读取 JSON 文件；不存在返回 None（可选产物）。"""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_required_json(path: Path, what: str) -> dict:
    """读取必需 JSON 产物；缺失时报可读错误（前端提示重新生成产物）。"""
    if not path.is_file():
        raise FileNotFoundError(f"{what}产物缺失：{path}（请先完成最终评测再启动界面）")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def artifact_file_records(artifacts_root: str | Path | None = None) -> list[dict]:
    """登记全部跟踪产物的存在性、字节数与 SHA-256（实际读取文件计算，非手填）。

    返回 list[dict]：``{key, path, exists, bytes, sha256}``，``path`` 为相对
    artifacts 根目录的 posix 路径；不存在的文件 ``bytes/sha256`` 为 None。
    """
    root = _artifacts_root(artifacts_root)
    records: list[dict] = []
    for key, rel in TRACKED_FILES:
        path = root / rel
        record: dict = {
            "key": key,
            "path": rel.as_posix(),
            "exists": path.is_file(),
            "bytes": None,
            "sha256": None,
        }
        if record["exists"]:
            data = path.read_bytes()
            record["bytes"] = len(data)
            record["sha256"] = hashlib.sha256(data).hexdigest()
        records.append(record)
    return records


# --- 预测明细：读取、逐行校验与增强 -----------------------------------------------


def _validated_row(raw: dict, path: Path, lineno: int) -> dict:
    """解析并校验单行原始 CSV 记录；任何不一致都报可读错误（拒绝伪造值）。"""

    def _num(col: str, cast):
        try:
            return cast(raw[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{path} 第 {lineno} 行 {col} 解析失败：{raw[col]!r}"
            ) from exc

    label = _num("label", int)
    prediction = _num("prediction", int)
    prob_pos = _num("prob_positive", float)
    prob_neg = _num("prob_negative", float)
    confidence = _num("confidence", float)
    correct = _num("correct", int)
    latency_ms = _num("latency_ms", float)

    where = f"{path} 第 {lineno} 行（id={raw.get('id')!r}）"
    if label not in (0, 1):
        raise ValueError(f"{where} label 只能为 0/1，得到 {label}")
    if prediction not in (0, 1):
        raise ValueError(f"{where} prediction 只能为 0/1，得到 {prediction}")
    for name, value in (
        ("prob_positive", prob_pos),
        ("prob_negative", prob_neg),
        ("confidence", confidence),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{where} {name} 超出 [0,1]：{value}")
    prob_sum_gap = abs(prob_pos + prob_neg - 1.0)
    if prob_sum_gap > PROB_TOL:
        raise ValueError(
            f"{where} prob_positive+prob_negative 与 1 相差 {prob_sum_gap:.2e}，超出容差"
        )
    expected_pred = 1 if prob_pos >= 0.5 else 0
    if prediction != expected_pred and abs(prob_pos - 0.5) > PROB_TOL:
        raise ValueError(
            f"{where} prediction={prediction} 与 prob_positive={prob_pos} 的 "
            "0.5 阈值判定不一致"
        )
    conf_gap = abs(confidence - max(prob_pos, prob_neg))
    if conf_gap > PROB_TOL:
        raise ValueError(
            f"{where} confidence={confidence} 与预测类别概率 {max(prob_pos, prob_neg)} "
            f"相差 {conf_gap:.2e}，超出容差"
        )
    if correct not in (0, 1):
        raise ValueError(f"{where} correct 只能为 0/1，得到 {correct}")
    if correct != int(prediction == label):
        raise ValueError(f"{where} correct 与 (label==prediction) 不一致")
    if latency_ms < 0:
        raise ValueError(f"{where} latency_ms 为负：{latency_ms}")
    return {
        "id": str(raw["id"]),
        "review": str(raw["review"]),
        "label": label,
        "prediction": prediction,
        "prob_positive": prob_pos,
        "prob_negative": prob_neg,
        "confidence": confidence,
        "correct": correct,
        "latency_ms": latency_ms,
    }


def _enriched_row(row: dict) -> dict:
    """补充展示字段：标签名、review 长度、否定/转折规则候选分片。"""
    review = row["review"]
    enriched = dict(row)
    enriched["label_name"] = LABEL_NAMES[row["label"]]
    enriched["prediction_name"] = LABEL_NAMES[row["prediction"]]
    enriched["correct"] = bool(row["correct"])
    enriched["review_length"] = len(review)
    enriched["negation"] = mark_negation(review)
    enriched["contrast"] = mark_contrast(review)
    enriched["slice"] = assign_slice(review)
    return enriched


def read_predictions_csv(path: str | Path) -> list[dict]:
    """读取预测明细 CSV 并逐行校验，返回增强行 list[dict]。

    行 schema：``{id, review, label, label_name, prediction, prediction_name,
    correct(bool), prob_positive, prob_negative, confidence, latency_ms,
    review_length, negation(bool), contrast(bool), slice}``；
    ``slice`` ∈ negation/contrast/both/plain（analysis 的透明规则候选）。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"预测明细 CSV 不存在：{path}")
    rows: list[dict] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 无表头：{path}")
        missing = [c for c in PREDICTION_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少必需列 {missing}：{path}")
        for lineno, raw in enumerate(reader, start=2):
            row = _validated_row(raw, path, lineno)
            if row["id"] in seen_ids:
                raise ValueError(f"CSV 存在重复 id：{row['id']!r}（{path}）")
            seen_ids.add(row["id"])
            rows.append(_enriched_row(row))
    if not rows:
        raise ValueError(f"CSV 无数据行：{path}")
    return rows


def load_test_predictions(artifacts_root: str | Path | None = None) -> list[dict]:
    """读取最终 test 预测明细（artifacts/final/laya/evaluation/test_predictions.csv）。"""
    return read_predictions_csv(_artifacts_root(artifacts_root) / TEST_PREDICTIONS)


# --- 预测明细：筛选 / 搜索 / 排序 --------------------------------------------------


def _parse_binary_filter(value, name: str) -> int | None:
    """把 0/1/all 筛选参数解析为 0/1/None（None 表示不过滤）。"""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "all", "*"):
        return None
    if text in ("0", "1"):
        return int(text)
    raise ValueError(f"{name} 只允许 0/1/all，得到 {value!r}")


def filter_predictions(
    rows: list[dict],
    *,
    label=None,
    prediction=None,
    result=None,
    slice_name=None,
    search: str | None = None,
    sort_by: str = "id",
    order: str = "asc",
    limit: int | None = None,
) -> list[dict]:
    """对增强预测行做筛选/搜索/排序（纯函数，便于前端消费与测试）。

    参数：
    - ``label`` / ``prediction``：``"0"|"1"|"all"|None``；
    - ``result``：``"correct"|"wrong"|"all"|None``；
    - ``slice_name``：``negation|contrast|both|plain|all|None``；
    - ``search``：对 id 与 review 的不区分大小写子串匹配；
    - ``sort_by`` ∈ SORT_FIELDS；``order`` ∈ {"asc","desc"}（稳定排序）；
    - ``limit``：正整数截断，None 表示不截断。

    输入必须是 ``load_test_predictions`` / ``read_predictions_csv`` 的输出行。
    非法参数统一抛 ``ValueError``（消息可读，服务层转 400）。
    """
    label_f = _parse_binary_filter(label, "label")
    prediction_f = _parse_binary_filter(prediction, "prediction")

    if result is None or str(result).strip().lower() in ("", "all", "*"):
        result_f: bool | None = None
    else:
        text = str(result).strip().lower()
        if text not in ("correct", "wrong"):
            raise ValueError(f"result 只允许 correct/wrong/all，得到 {result!r}")
        result_f = text == "correct"

    if slice_name is None or str(slice_name).strip().lower() in ("", "all", "*"):
        slice_f: str | None = None
    else:
        slice_f = str(slice_name).strip().lower()
        if slice_f not in ("negation", "contrast", "both", "plain"):
            raise ValueError(
                f"slice 只允许 negation/contrast/both/plain/all，得到 {slice_name!r}"
            )

    if sort_by not in SORT_FIELDS:
        raise ValueError(f"sort_by 只允许 {SORT_FIELDS}，得到 {sort_by!r}")
    if order not in ("asc", "desc"):
        raise ValueError(f"order 只允许 asc/desc，得到 {order!r}")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
    ):
        raise ValueError(f"limit 必须是正整数，得到 {limit!r}")

    out = rows
    if label_f is not None:
        out = [r for r in out if r["label"] == label_f]
    if prediction_f is not None:
        out = [r for r in out if r["prediction"] == prediction_f]
    if result_f is not None:
        out = [r for r in out if r["correct"] is result_f]
    if slice_f is not None:
        out = [r for r in out if r["slice"] == slice_f]
    if search is not None and str(search).strip():
        query = str(search).strip().lower()
        out = [
            r for r in out if query in r["id"].lower() or query in r["review"].lower()
        ]

    out = sorted(out, key=lambda r: r[sort_by], reverse=order == "desc")
    if limit is not None:
        out = out[:limit]
    return out


# --- 图形数据：混淆矩阵 / 可靠性 / 风险—覆盖 --------------------------------------


def confusion_matrix(rows: list[dict]) -> dict:
    """混淆矩阵（纯函数）。

    返回：``{n_total, true_negative, false_positive, false_negative,
    true_positive, matrix(2x2), axis}``；``matrix`` 行=真实标签（负向,正向）、
    列=预测标签（负向,正向），``axis`` 附带可读轴名。
    """
    tn = fp = fn = tp = 0
    for r in rows:
        true_neg = r["label"] == 0
        pred_neg = r["prediction"] == 0
        if true_neg and pred_neg:
            tn += 1
        elif true_neg and not pred_neg:
            fp += 1
        elif not true_neg and pred_neg:
            fn += 1
        else:
            tp += 1
    return {
        "n_total": len(rows),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "matrix": [[tn, fp], [fn, tp]],
        "axis": {
            "rows": ["真实负向 (label=0)", "真实正向 (label=1)"],
            "cols": ["预测负向 (prediction=0)", "预测正向 (prediction=1)"],
        },
    }


def reliability_bins(rows: list[dict], n_bins: int = 15) -> dict:
    """可靠性图分箱数据（纯函数，口径与 metrics.expected_calibration_error 一致）。

    confidence = max(p, 1-p)（预测类别概率），[0,1] 等宽 ``n_bins`` 箱、
    左闭右开（最后一箱含 1.0）；空箱 ``count=0``、指标为 None。
    返回：``{n_bins, bins: [{bin_index, bin_low, bin_high, count, accuracy,
    mean_confidence, gap, empty}]}``；``gap = |accuracy - mean_confidence|``。
    """
    if n_bins < 1:
        raise ValueError(f"n_bins 必须 >= 1，得到 {n_bins}")
    if not rows:
        raise ValueError("rows 为空")
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(n_bins)]
    for r in rows:
        confidence = max(r["prob_positive"], 1.0 - r["prob_positive"])
        idx = min(int(confidence * n_bins), n_bins - 1)
        buckets[idx].append((int(bool(r["correct"])), confidence))

    bins: list[dict] = []
    for index, bucket in enumerate(buckets):
        entry: dict = {
            "bin_index": index,
            "bin_low": index / n_bins,
            "bin_high": (index + 1) / n_bins,
            "count": len(bucket),
            "accuracy": None,
            "mean_confidence": None,
            "gap": None,
            "empty": not bucket,
        }
        if bucket:
            accuracy = sum(c for c, _ in bucket) / len(bucket)
            mean_conf = sum(cf for _, cf in bucket) / len(bucket)
            entry["accuracy"] = accuracy
            entry["mean_confidence"] = mean_conf
            entry["gap"] = abs(accuracy - mean_conf)
        bins.append(entry)
    return {"n_bins": n_bins, "bins": bins}


def risk_coverage(rows: list[dict]) -> dict:
    """风险—覆盖曲线数据（纯函数），含随机拒答基线。

    口径：按 confidence 升序排序，先拒绝最不确定的样本；第 k 个点表示
    拒绝 k 条后保留集的错误率（risk）与保留比例（coverage）。
    ``random_baseline``：均匀随机拒答不改变保留集的期望错误率，故为
    整体错误率的常数线（理论值，非模拟采样）。
    返回：``{criterion, points: [{coverage, risk, n_kept, n_rejected}],
    overall_error_rate, random_baseline: {risk, points, description}}``。
    """
    n = len(rows)
    if n == 0:
        raise ValueError("rows 为空")
    ordered = sorted(rows, key=lambda r: r["confidence"])
    overall = sum(1 for r in rows if not r["correct"]) / n
    points: list[dict] = []
    for rejected in range(n):
        kept = ordered[rejected:]
        kept_n = len(kept)
        errors = sum(1 for r in kept if not r["correct"])
        points.append(
            {
                "coverage": kept_n / n,
                "risk": errors / kept_n,
                "n_kept": kept_n,
                "n_rejected": rejected,
            }
        )
    return {
        "criterion": (
            "按 confidence 升序拒答（先拒绝最不确定样本）；coverage=保留比例，"
            "risk=保留集错误率"
        ),
        "points": points,
        "overall_error_rate": overall,
        "random_baseline": {
            "risk": overall,
            "points": [
                {"coverage": 0.0, "risk": overall},
                {"coverage": 1.0, "risk": overall},
            ],
            "description": "随机拒答基线：均匀随机拒绝不改变保留集的期望错误率（整体错误率常数线）",
        },
    }


# --- 分片分析（复用 analysis 透明规则候选） ----------------------------------------


def slice_reports(rows: list[dict]) -> dict[str, dict]:
    """否定/转折/both/plain 分片汇总（复用 analysis.summarize_all_slices 口径）。"""
    prediction_rows = [
        PredictionRow(
            id=r["id"],
            review=r["review"],
            label=r["label"],
            prob_positive=r["prob_positive"],
            prediction=r["prediction"],
            confidence=r["confidence"],
            correct=int(r["correct"]),
        )
        for r in rows
    ]
    return {
        name: report.to_dict()
        for name, report in summarize_all_slices(prediction_rows).items()
    }


def _metrics_check(rows: list[dict], reported: dict) -> dict:
    """从预测明细复算指标并与 test_metrics.json 上报值逐项对比。

    概率类指标容差 1e-6、latency 容差 1e-3（CSV 取整的浮点表示误差）。
    返回 ``{recomputed, reported_subset, max_abs_diff, consistent, tolerance}``。
    """
    recomputed = compute_metrics(
        [r["label"] for r in rows],
        [r["prob_positive"] for r in rows],
        latency_ms=[r["latency_ms"] for r in rows],
    )
    diffs: dict[str, float] = {}
    reported_subset: dict = {}
    for key in ("accuracy", "macro_f1", "negative_recall", "positive_recall", "ece"):
        if reported.get(key) is None or recomputed.get(key) is None:
            continue
        diff = abs(float(recomputed[key]) - float(reported[key]))
        diffs[key] = diff
        reported_subset[key] = reported[key]
    reported_latency = reported.get("latency") or {}
    for key, value in reported_latency.items():
        diff = abs(float(recomputed["latency"][key]) - float(value))
        diffs[f"latency.{key}"] = diff
    reported_subset["latency"] = reported_latency
    consistent = all(
        diff <= (LATENCY_METRIC_TOL if k.startswith("latency.") else PROB_METRIC_TOL)
        for k, diff in diffs.items()
    )
    return {
        "recomputed": recomputed,
        "reported_subset": reported_subset,
        "max_abs_diff": max(diffs.values()) if diffs else 0.0,
        "consistent": bool(consistent),
        "tolerance": {
            "probability_metrics": PROB_METRIC_TOL,
            "latency": LATENCY_METRIC_TOL,
        },
    }


# --- 组装层：overview / predictions / analysis / provenance ------------------------


def build_overview(artifacts_root: str | Path | None = None) -> dict:
    """`GET /api/overview` 数据：最终指标与 meta（verbatim），附数据审计与产物哈希。

    返回 schema：``{schema, metrics(=test_metrics.json 原文), data_audit
    (=audit.json 原文或 None), artifacts(哈希血缘), source_note}``。
    """
    root = _artifacts_root(artifacts_root)
    return {
        "schema": OVERVIEW_SCHEMA,
        "metrics": _load_required_json(root / TEST_METRICS, "最终评测指标"),
        "data_audit": _load_json(root / DATA_AUDIT),
        "artifacts": artifact_file_records(root),
        "source_note": "全部指标与 meta 来自最终实验产物，数据层只读取校验，不计算、不手填。",
    }


def build_predictions(
    artifacts_root: str | Path | None = None,
    *,
    label=None,
    prediction=None,
    result=None,
    slice_name=None,
    search: str | None = None,
    sort_by: str = "id",
    order: str = "asc",
    limit: int | None = None,
) -> dict:
    """`GET /api/predictions` 数据：逐条预测 + 筛选/搜索/排序。

    返回 schema：``{schema, total, returned, summary: {n, n_correct, n_wrong,
    accuracy}, filters(参数回显), rows}``；``rows`` 行 schema 见
    ``read_predictions_csv``。
    """
    root = _artifacts_root(artifacts_root)
    rows = load_test_predictions(root)
    filtered = filter_predictions(
        rows,
        label=label,
        prediction=prediction,
        result=result,
        slice_name=slice_name,
        search=search,
        sort_by=sort_by,
        order=order,
        limit=limit,
    )
    n_correct = sum(1 for r in filtered if r["correct"])
    return {
        "schema": PREDICTIONS_SCHEMA,
        "total": len(rows),
        "returned": len(filtered),
        "summary": {
            "n": len(filtered),
            "n_correct": n_correct,
            "n_wrong": len(filtered) - n_correct,
            "accuracy": n_correct / len(filtered) if filtered else None,
        },
        "filters": {
            "label": label,
            "prediction": prediction,
            "result": result,
            "slice": slice_name,
            "search": search,
            "sort_by": sort_by,
            "order": order,
            "limit": limit,
        },
        "rows": filtered,
    }


def build_external_diagnostic(artifacts_root: str | Path | None = None) -> dict:
    """域外诊断独立数据块（官方样例 + MAiDE 迁移审计）。

    读 ``artifacts/external_audit/transfer_summary.json``（verbatim）；文件缺失时
    ``exists=False`` 且 ``summary=None``，不使用任何替代值。
    """
    root = _artifacts_root(artifacts_root)
    summary = _load_json(root / TRANSFER_SUMMARY)
    return {
        "schema": ANALYSIS_EXTERNAL_SCHEMA,
        "exists": summary is not None,
        "summary": summary,
        "source": TRANSFER_SUMMARY.as_posix(),
        "note": "域外诊断与内部留出集相互独立，仅作展示对照，不并入主指标。",
    }


def build_analysis(artifacts_root: str | Path | None = None) -> dict:
    """`GET /api/analysis` 数据：混淆矩阵、可靠性、风险—覆盖、分片与一致性自检。

    返回 schema：``{schema, n_samples, confusion_matrix, reliability,
    risk_coverage, slices, metrics_check, latency(=上报 latency 原文),
    external_diagnostic(独立域外数据块), notes}``。
    """
    root = _artifacts_root(artifacts_root)
    rows = load_test_predictions(root)
    reported = _load_required_json(root / TEST_METRICS, "最终评测指标")
    notes = [
        (
            "否定/转折分片为透明字符串规则候选（非人工金标）："
            f"negation markers={list(NEGATION_MARKERS)}，"
            f"contrast markers={list(CONTRAST_MARKERS)}，"
            f"否定匹配前遮蔽惯用语 {list(NEGATION_EXCLUSIONS)}；"
            "命中仅用于定位人工复查对象。"
        ),
        (
            "可靠性分箱与 ECE 复用 metrics.py 的 15 等宽箱口径"
            "（confidence=max(p,1-p)），与最终评测同口径；metrics_check 给出"
            "复算与上报值的逐项差异。"
        ),
        "风险—覆盖按 confidence 升序拒答构造；随机拒答基线为整体错误率常数线。",
    ]
    return {
        "schema": ANALYSIS_SCHEMA,
        "n_samples": len(rows),
        "confusion_matrix": confusion_matrix(rows),
        "reliability": reliability_bins(rows),
        "risk_coverage": risk_coverage(rows),
        "slices": slice_reports(rows),
        "metrics_check": _metrics_check(rows, reported),
        "latency": reported.get("latency"),
        "external_diagnostic": build_external_diagnostic(root),
        "notes": notes,
    }


def build_provenance(artifacts_root: str | Path | None = None) -> dict:
    """`GET /api/provenance` 数据：数据、模型、配置与哈希血缘。

    返回 schema：``{schema, run_config, temperature, run_summary,
    fusion_summary, data_audit, external_diagnostic, files(哈希血缘),
    model_revision, note}``；JSON 产物均为文件原文，缺失项为 None。
    """
    root = _artifacts_root(artifacts_root)
    config = _load_required_json(root / RUN_CONFIG, "最终模型 run config")
    return {
        "schema": PROVENANCE_SCHEMA,
        "run_config": config,
        "temperature": _load_json(root / TEMPERATURE),
        "run_summary": _load_json(root / RUN_SUMMARY),
        "fusion_summary": _load_json(root / FUSION_SUMMARY),
        "data_audit": _load_json(root / DATA_AUDIT),
        "external_diagnostic": build_external_diagnostic(root),
        "files": artifact_file_records(root),
        "model_revision": config.get("revision"),
        "note": "sha256 为数据层对实际读取文件的计算值；path 相对 artifacts 根目录。",
    }
