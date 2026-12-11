"""ui_data 数据层与 server 纯函数测试。

覆盖（按任务要求）：
- 数据形状 / 筛选 / 搜索 / 排序（合成数据，始终运行）；
- 概率与指标一致（合成 tmp artifacts + 本机最终 artifacts 的一致性自检）；
- 无伪造值（逐行校验规则 + 真实产物不变式）；
- server 纯函数（上传校验、run 目录、worker 响应识别、状态与下载解析；
  FastAPI 未安装也可运行，真实启动由主代理统一验收）。

真实产物测试在本机存在最终 artifacts 时运行，缺失则 skip（产物不进 Git）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import re
from datetime import datetime
from pathlib import Path

import pytest

from analysis import assign_slice, mark_contrast, mark_negation
from metrics import compute_metrics, expected_calibration_error
from ui_data import (
    build_analysis,
    build_external_diagnostic,
    build_overview,
    build_predictions,
    build_provenance,
    confusion_matrix,
    filter_predictions,
    load_test_predictions,
    read_predictions_csv,
    reliability_bins,
    risk_coverage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_ROOT = REPO_ROOT / "artifacts"
REAL_METRICS_PATH = REAL_ROOT / "final/laya/evaluation/test_metrics.json"


# --- 合成数据（与真实 CSV 同列、同取整口径） ---------------------------------------


def synthetic_rows() -> list[dict]:
    """8 行合成增强预测行：覆盖正误两类、四个分片、不同置信度与耗时。"""
    spec = [
        ("t-001", 1, 1, 0.95, 10.0, "房间干净，服务热情"),
        ("t-002", 0, 0, 0.05, 12.0, "卫生很差，不会再来了"),
        ("t-003", 1, 0, 0.30, 15.0, "位置不错，但隔音差"),
        ("t-004", 0, 1, 0.80, 20.0, "没什么问题，但是价格太贵"),
        ("t-005", 1, 1, 0.70, 11.0, "早餐丰富，性价比高"),
        ("t-006", 0, 0, 0.10, 14.0, "未提供发票，也没有道歉"),
        ("t-007", 1, 1, 0.99, 13.0, "然而价格却很实惠"),
        ("t-008", 0, 1, 0.60, 30.0, "别订这家，千万别来"),
    ]
    rows = []
    for id_, label, pred, pp, lat, review in spec:
        rows.append(
            {
                "id": id_,
                "review": review,
                "label": label,
                "label_name": "负向" if label == 0 else "正向",
                "prediction": pred,
                "prediction_name": "负向" if pred == 0 else "正向",
                "prob_positive": pp,
                "prob_negative": 1.0 - pp,
                "confidence": max(pp, 1.0 - pp),
                "correct": pred == label,
                "latency_ms": lat,
                "review_length": len(review),
                "negation": mark_negation(review),
                "contrast": mark_contrast(review),
                "slice": assign_slice(review),
            }
        )
    return rows


def csv_text(rows: list[dict]) -> str:
    """按真实产物列序与 6 位小数取整格式合成 CSV 文本（含 CRLF）。"""
    header = (
        "id,review,label,prob_negative,prob_positive,prediction,confidence,"
        "correct,latency_ms"
    )
    lines = [header]
    for r in rows:
        pp = r["prob_positive"]
        # confidence 默认按预测类概率取整；显式给出（破坏用例）时按原值写入
        confidence = r.get("confidence", max(pp, 1.0 - pp))
        lines.append(
            ",".join(
                [
                    r["id"],
                    f'"{r["review"]}"',
                    str(r["label"]),
                    f"{1.0 - pp:.6f}",
                    f"{pp:.6f}",
                    str(r["prediction"]),
                    f"{confidence:.6f}",
                    "1" if r["correct"] else "0",
                    f"{r['latency_ms']:.3f}",
                ]
            )
        )
    return "\r\n".join(lines) + "\r\n"


def write_tmp_artifacts(tmp_path: Path, rows: list[dict], metrics: dict | None = None):
    """搭一个最小 artifacts 树：final/laya 评测产物 + config + audit。"""
    final = tmp_path / "final/laya"
    (final / "evaluation").mkdir(parents=True)
    (final / "evaluation" / "test_predictions.csv").write_text(
        csv_text(rows), encoding="utf-8"
    )
    if metrics is None:
        metrics = compute_metrics(
            [r["label"] for r in rows],
            [r["prob_positive"] for r in rows],
            latency_ms=[r["latency_ms"] for r in rows],
        )
    (final / "evaluation" / "test_metrics.json").write_text(
        json.dumps(metrics), encoding="utf-8"
    )
    (final / "config.json").write_text(
        json.dumps({"revision": "abc123", "decision_threshold": 0.5}),
        encoding="utf-8",
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "audit.json").write_text(
        json.dumps({"seed": 42, "splits": {}}), encoding="utf-8"
    )
    return tmp_path


# --- 筛选 / 搜索 / 排序 -------------------------------------------------------------


def test_filter_by_label_prediction_result():
    rows = synthetic_rows()
    assert all(r["label"] == 0 for r in filter_predictions(rows, label="0"))
    assert len(filter_predictions(rows, label="1")) == 4
    assert len(filter_predictions(rows, prediction="1")) == 5
    wrong = filter_predictions(rows, result="wrong")
    assert [r["id"] for r in wrong] == ["t-003", "t-004", "t-008"]
    correct = filter_predictions(rows, result="correct")
    assert len(correct) == 5 and all(r["correct"] for r in correct)
    assert len(filter_predictions(rows, label="0", result="wrong")) == 2
    assert len(filter_predictions(rows, label="all")) == 8


def test_filter_by_slice_and_search():
    rows = synthetic_rows()
    assert [r["id"] for r in filter_predictions(rows, slice_name="negation")] == [
        "t-002",
        "t-006",
        "t-008",
    ]
    assert [r["id"] for r in filter_predictions(rows, slice_name="contrast")] == [
        "t-003",
        "t-007",
    ]
    assert len(filter_predictions(rows, slice_name="both")) == 1
    assert len(filter_predictions(rows, slice_name="plain")) == 2
    assert [r["id"] for r in filter_predictions(rows, search="隔音")] == ["t-003"]
    assert len(filter_predictions(rows, search="t-00")) == 8
    assert len(filter_predictions(rows, search="  T-00  ")) == 8  # 去空白、大小写不敏感
    assert filter_predictions(rows, search="不存在关键词xyz") == []


def test_sort_and_limit():
    rows = synthetic_rows()
    desc = filter_predictions(rows, sort_by="confidence", order="desc")
    assert [r["confidence"] for r in desc] == sorted(
        (r["confidence"] for r in rows), reverse=True
    )
    assert desc[0]["id"] == "t-007"
    asc = filter_predictions(rows, sort_by="latency_ms", order="asc")
    assert [r["latency_ms"] for r in asc] == sorted(r["latency_ms"] for r in rows)
    by_len = filter_predictions(rows, sort_by="review_length", order="desc")
    assert by_len[0]["id"] == "t-004"
    assert len(filter_predictions(rows, limit=3)) == 3
    # 稳定排序：相同 confidence 保持原顺序
    tied = filter_predictions(
        [r for r in rows if r["confidence"] == 0.95], sort_by="confidence"
    )
    assert [r["id"] for r in tied] == ["t-001", "t-002"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"label": "2"}, "label 只允许"),
        ({"prediction": "true"}, "prediction 只允许"),
        ({"result": "bad"}, "result 只允许"),
        ({"slice_name": "neg"}, "slice 只允许"),
        ({"sort_by": "review"}, "sort_by 只允许"),
        ({"order": "up"}, "order 只允许"),
        ({"limit": 0}, "limit"),
        ({"limit": -1}, "limit"),
        ({"limit": "3"}, "limit"),
    ],
)
def test_filter_param_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        filter_predictions(synthetic_rows(), **kwargs)


# --- CSV 读取与逐行校验（无伪造值） -------------------------------------------------


def test_read_predictions_csv_roundtrip(tmp_path):
    path = tmp_path / "preds.csv"
    path.write_text(csv_text(synthetic_rows()), encoding="utf-8")
    rows = read_predictions_csv(path)
    assert len(rows) == 8
    first = rows[0]
    assert first["id"] == "t-001"
    assert first["label_name"] == "正向" and first["prediction_name"] == "正向"
    assert first["correct"] is True
    assert first["slice"] == "plain"
    assert first["review_length"] == len(first["review"])
    assert first["prob_negative"] == pytest.approx(1.0 - first["prob_positive"])


def test_read_predictions_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="预测明细 CSV"):
        read_predictions_csv(tmp_path / "nope.csv")


def _expect_value_error(tmp_path, mutate, match):
    rows = synthetic_rows()
    mutate(rows)
    path = tmp_path / "preds.csv"
    path.write_text(csv_text(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_predictions_csv(path)


def test_csv_validation_rejects_fabricated_values(tmp_path):
    _expect_value_error(
        tmp_path, lambda rs: rs.__setitem__(0, {**rs[0], "label": 2}), "label 只能为"
    )
    _expect_value_error(
        tmp_path,
        lambda rs: rs.__setitem__(0, {**rs[0], "prediction": 3}),
        "prediction 只能为",
    )
    _expect_value_error(
        tmp_path,
        lambda rs: rs.__setitem__(0, {**rs[0], "prob_positive": 1.5}),
        "超出 \\[0,1\\]",
    )
    _expect_value_error(
        tmp_path,
        lambda rs: rs.__setitem__(0, {**rs[0], "confidence": 0.1}),
        "confidence",
    )
    _expect_value_error(
        tmp_path,
        # t-003 是错误预测（label≠prediction），correct 却填 1 → 不一致
        lambda rs: rs.__setitem__(2, {**rs[2], "correct": True}),
        "correct",
    )
    _expect_value_error(
        tmp_path,
        lambda rs: rs.__setitem__(0, {**rs[0], "prediction": 0, "prob_positive": 0.95}),
        "阈值判定",
    )
    _expect_value_error(
        tmp_path,
        lambda rs: rs.__setitem__(0, {**rs[0], "latency_ms": -1.0}),
        "latency_ms 为负",
    )


def test_csv_validation_duplicate_id(tmp_path):
    rows = synthetic_rows()
    rows[1] = {**rows[1], "id": rows[0]["id"]}
    path = tmp_path / "preds.csv"
    path.write_text(csv_text(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="重复 id"):
        read_predictions_csv(path)


def test_csv_validation_header_and_empty(tmp_path):
    path = tmp_path / "no_header.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="无表头"):
        read_predictions_csv(path)
    header_only = tmp_path / "header_only.csv"
    header_only.write_text(
        "id,review,label,prob_negative,prob_positive,prediction,confidence,correct,latency_ms\r\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="无数据行"):
        read_predictions_csv(header_only)
    missing_col = tmp_path / "missing_col.csv"
    missing_col.write_text(
        "id,review,label,prob_positive,prediction,confidence,correct,latency_ms\r\n"
        "a,文本,1,0.9,1,0.9,1,10.0\r\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="缺少必需列"):
        read_predictions_csv(missing_col)


def test_csv_validation_probability_sum(tmp_path):
    # prob_negative 与 1-prob_positive 偏差超出容差 → 拒绝
    path = tmp_path / "bad_sum.csv"
    bad = (
        "id,review,label,prob_negative,prob_positive,prediction,confidence,"
        "correct,latency_ms\r\n"
        "a,文本,1,0.2,0.9,1,0.9,1,10.0\r\n"
    )
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError, match="prob_positive\\+prob_negative"):
        read_predictions_csv(path)


# --- 混淆矩阵 / 可靠性 / 风险—覆盖 --------------------------------------------------


def test_confusion_matrix_counts():
    rows = synthetic_rows()
    cm = confusion_matrix(rows)
    assert cm["n_total"] == 8
    assert cm["true_negative"] == 2
    assert cm["false_positive"] == 2
    assert cm["false_negative"] == 1
    assert cm["true_positive"] == 3
    assert cm["matrix"] == [[2, 2], [1, 3]]
    assert sum(sum(row) for row in cm["matrix"]) == 8


def test_reliability_bins_shape_and_ece():
    rows = synthetic_rows()
    labels = [r["label"] for r in rows]
    probs = [r["prob_positive"] for r in rows]
    result = reliability_bins(rows)
    assert result["n_bins"] == 15
    assert len(result["bins"]) == 15
    assert sum(b["count"] for b in result["bins"]) == 8
    assert all(b["empty"] and b["accuracy"] is None for b in result["bins"][:7])
    assert all(b["bin_index"] >= 7 for b in result["bins"] if not b["empty"])
    assert all(
        b["bin_low"] == b["bin_index"] / 15
        and b["bin_high"] == (b["bin_index"] + 1) / 15
        for b in result["bins"]
    )
    ece_from_bins = sum(
        b["count"] / len(rows) * b["gap"] for b in result["bins"] if not b["empty"]
    )
    assert ece_from_bins == pytest.approx(
        expected_calibration_error(labels, probs), abs=1e-12
    )
    # 置信度 ≥ 0.5（conf = max(p, 1-p)），故前 7 个箱必为空；
    # 0.6*15 在浮点下截断为 8（与 metrics 同口径），分箱下界断言用 ≥ 7。
    assert all(b["empty"] for b in result["bins"][:7])
    nonempty = [b for b in result["bins"] if not b["empty"]]
    assert min(b["bin_index"] for b in nonempty) >= 7
    # 非空箱的 gap = |accuracy - mean_confidence|
    for b in result["bins"]:
        if not b["empty"]:
            assert b["gap"] == pytest.approx(abs(b["accuracy"] - b["mean_confidence"]))


def test_reliability_bins_validation():
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins(synthetic_rows(), n_bins=0)
    with pytest.raises(ValueError, match="rows 为空"):
        reliability_bins([])


def test_risk_coverage_shape_and_baseline():
    rows = synthetic_rows()
    rc = risk_coverage(rows)
    assert len(rc["points"]) == 8
    overall = 3 / 8
    assert rc["overall_error_rate"] == pytest.approx(overall)
    # 第 0 点：不拒答，风险等于整体错误率
    assert rc["points"][0]["coverage"] == pytest.approx(1.0)
    assert rc["points"][0]["risk"] == pytest.approx(overall)
    assert rc["points"][0]["n_kept"] == 8 and rc["points"][0]["n_rejected"] == 0
    # coverage 单调不增，risk ∈ [0,1]
    coverages = [p["coverage"] for p in rc["points"]]
    assert coverages == sorted(coverages, reverse=True)
    assert all(0.0 <= p["risk"] <= 1.0 for p in rc["points"])
    # 随机拒答基线 = 整体错误率常数线
    assert rc["random_baseline"]["risk"] == pytest.approx(overall)
    assert rc["random_baseline"]["points"][0]["risk"] == pytest.approx(overall)
    # 抽查：拒掉置信度最低的 1 条（t-008，错误样本）后，保留 7 条剩 2 错
    assert rc["points"][1]["n_kept"] == 7
    assert rc["points"][1]["risk"] == pytest.approx(2 / 7)
    # 最后一点保留 1 条（t-007，正确）→ risk 0
    assert rc["points"][-1]["n_kept"] == 1
    assert rc["points"][-1]["risk"] == pytest.approx(0.0)


def test_risk_coverage_empty():
    with pytest.raises(ValueError, match="rows 为空"):
        risk_coverage([])


# --- build_* 组装层（tmp artifacts） -----------------------------------------------


def test_build_overview_verbatim_and_hashes(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    overview = build_overview(root)
    assert overview["schema"] == "hotel-ui/overview/v1"
    written_metrics = json.loads(
        (root / "final/laya/evaluation/test_metrics.json").read_text(encoding="utf-8")
    )
    assert overview["metrics"] == written_metrics  # verbatim，无手填
    assert overview["data_audit"] == {"seed": 42, "splits": {}}
    records = {r["key"]: r for r in overview["artifacts"]}
    assert records["test_metrics"]["exists"] is True
    assert (
        records["test_metrics"]["sha256"]
        == hashlib.sha256(
            (root / "final/laya/evaluation/test_metrics.json").read_bytes()
        ).hexdigest()
    )
    assert records["transfer_summary"]["exists"] is False
    assert records["transfer_summary"]["sha256"] is None


def test_build_overview_missing_metrics(tmp_path):
    with pytest.raises(FileNotFoundError, match="最终评测指标"):
        build_overview(tmp_path)


def test_build_predictions_schema_and_filters(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    payload = build_predictions(root, label="0", result="wrong", sort_by="confidence")
    assert payload["schema"] == "hotel-ui/predictions/v1"
    assert payload["total"] == 8
    assert payload["returned"] == 2
    assert payload["summary"]["n"] == 2
    assert payload["summary"]["n_correct"] == 0
    assert payload["summary"]["accuracy"] == 0.0
    assert payload["filters"]["label"] == "0"
    # sort_by=confidence 默认升序：t-008 (0.60) 在 t-004 (0.80) 前
    assert [r["id"] for r in payload["rows"]] == ["t-008", "t-004"]
    empty = build_predictions(root, search="zzz-not-exist")
    assert empty["returned"] == 0 and empty["summary"]["accuracy"] is None


def test_build_analysis_consistent_flag(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    analysis = build_analysis(root)
    check = analysis["metrics_check"]
    assert check["consistent"] is True
    assert check["max_abs_diff"] == pytest.approx(0.0, abs=1e-12)
    assert check["recomputed"]["n_samples"] == 8
    assert analysis["n_samples"] == 8
    assert analysis["confusion_matrix"]["true_positive"] == 3
    assert len(analysis["reliability"]["bins"]) == 15
    assert len(analysis["risk_coverage"]["points"]) == 8
    assert analysis["slices"]["overall"]["n"] == 8
    assert (
        sum(
            analysis["slices"][s]["n"]
            for s in ("negation", "contrast", "both", "plain")
        )
        == 8
    )
    assert analysis["external_diagnostic"]["exists"] is False
    assert any("规则候选" in n for n in analysis["notes"])


def test_build_analysis_detects_inconsistent_metrics(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    metrics_path = root / "final/laya/evaluation/test_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["ece"] = metrics["ece"] + 0.05  # 模拟上报值与明细不符
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    check = build_analysis(root)["metrics_check"]
    assert check["consistent"] is False
    assert check["max_abs_diff"] == pytest.approx(0.05, abs=1e-9)


def test_build_external_diagnostic(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    missing = build_external_diagnostic(root)
    assert missing["exists"] is False and missing["summary"] is None
    transfer = {"overall": {"n_samples": 10, "accuracy": 0.5}}
    transfer_path = root / "external_audit/transfer_summary.json"
    transfer_path.parent.mkdir()
    transfer_path.write_text(json.dumps(transfer), encoding="utf-8")
    present = build_external_diagnostic(root)
    assert present["exists"] is True
    assert present["summary"] == transfer  # verbatim
    analysis = build_analysis(root)
    assert analysis["external_diagnostic"]["summary"] == transfer


def test_build_provenance(tmp_path):
    root = write_tmp_artifacts(tmp_path, synthetic_rows())
    (root / "final/laya/temperature.json").write_text(
        json.dumps({"temperature": 1.07}), encoding="utf-8"
    )
    prov = build_provenance(root)
    assert prov["schema"] == "hotel-ui/provenance/v1"
    assert prov["run_config"]["revision"] == "abc123"
    assert prov["model_revision"] == "abc123"
    assert prov["temperature"] == {"temperature": 1.07}
    assert prov["run_summary"] is None and prov["fusion_summary"] is None
    keys = {r["key"] for r in prov["files"]}
    assert keys == {
        "test_metrics",
        "test_predictions",
        "run_config",
        "run_temperature",
        "run_summary",
        "fusion_summary",
        "data_audit",
        "transfer_summary",
    }
    preds = next(r for r in prov["files"] if r["key"] == "test_predictions")
    assert (
        preds["sha256"]
        == hashlib.sha256(
            (root / "final/laya/evaluation/test_predictions.csv").read_bytes()
        ).hexdigest()
    )


def test_build_provenance_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="run config"):
        build_provenance(tmp_path)


# --- 真实最终产物一致性（本机 artifacts 存在时运行） --------------------------------

requires_real = pytest.mark.skipif(
    not REAL_METRICS_PATH.is_file(),
    reason="本机缺少最终 artifacts（不进 Git，缺失即跳过）",
)


@requires_real
def test_real_row_count_matches_metrics():
    rows = load_test_predictions(REAL_ROOT)
    reported = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    assert len(rows) == reported["n_samples"] == 776
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["label"] for r in rows} == {0, 1}


@requires_real
def test_real_metrics_consistency():
    """从预测明细复算的指标必须与 test_metrics.json 一致（概率指标 1e-6 / latency 1e-3）。"""
    rows = load_test_predictions(REAL_ROOT)
    reported = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    recomputed = compute_metrics(
        [r["label"] for r in rows],
        [r["prob_positive"] for r in rows],
        latency_ms=[r["latency_ms"] for r in rows],
    )
    for key in ("accuracy", "macro_f1", "negative_recall", "positive_recall"):
        assert recomputed[key] == pytest.approx(reported[key], abs=1e-6)
    assert recomputed["ece"] == pytest.approx(reported["ece"], abs=1e-6)
    assert reported["ece_n_bins"] == 15
    for key, value in reported["latency"].items():
        assert recomputed["latency"][key] == pytest.approx(value, abs=1e-3)
    check = build_analysis(REAL_ROOT)["metrics_check"]
    assert check["consistent"] is True
    assert check["max_abs_diff"] <= 1e-3


@requires_real
def test_real_no_fabricated_values():
    rows = load_test_predictions(REAL_ROOT)
    for r in rows:
        assert 0.0 <= r["prob_positive"] <= 1.0
        assert 0.0 <= r["prob_negative"] <= 1.0
        assert 0.0 <= r["confidence"] <= 1.0
        for value in (
            r["prob_positive"],
            r["prob_negative"],
            r["confidence"],
            r["latency_ms"],
        ):
            assert math.isfinite(value)
        assert r["prob_positive"] + r["prob_negative"] == pytest.approx(1.0, abs=1e-6)
        assert r["confidence"] == pytest.approx(
            max(r["prob_positive"], r["prob_negative"]), abs=1e-6
        )
        assert r["correct"] is (r["prediction"] == r["label"])
        assert r["latency_ms"] > 0.0
        assert r["review"] != ""
        assert r["slice"] in ("negation", "contrast", "both", "plain")


@requires_real
def test_real_confusion_supports_match_metrics():
    rows = load_test_predictions(REAL_ROOT)
    reported = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    cm = confusion_matrix(rows)
    assert cm["true_positive"] + cm["false_negative"] == reported["positive_support"]
    assert cm["true_negative"] + cm["false_positive"] == reported["negative_support"]
    assert cm["n_total"] == reported["n_samples"]


@requires_real
def test_real_reliability_bins_and_slices():
    analysis = build_analysis(REAL_ROOT)
    bins = analysis["reliability"]["bins"]
    assert len(bins) == 15
    assert sum(b["count"] for b in bins) == 776
    # confidence ≥ 0.5（conf = max(p,1-p)），前 7 个箱必为空
    assert all(b["empty"] for b in bins[:7])
    assert min(b["bin_index"] for b in bins if not b["empty"]) >= 7
    slices = analysis["slices"]
    assert slices["overall"]["n"] == 776
    assert sum(slices[s]["n"] for s in ("negation", "contrast", "both", "plain")) == 776
    for rep in slices.values():
        assert isinstance(rep["sufficient_sample"], bool)
        assert isinstance(rep["notes"], list)


@requires_real
def test_real_risk_coverage():
    rows = load_test_predictions(REAL_ROOT)
    reported = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    rc = risk_coverage(rows)
    assert len(rc["points"]) == 776
    assert rc["overall_error_rate"] == pytest.approx(
        1.0 - reported["accuracy"], abs=1e-9
    )
    assert rc["points"][0]["risk"] == pytest.approx(rc["overall_error_rate"])
    assert rc["random_baseline"]["risk"] == pytest.approx(rc["overall_error_rate"])


@requires_real
def test_real_overview_and_provenance_hashes():
    overview = build_overview(REAL_ROOT)
    reported_raw = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    assert overview["metrics"] == reported_raw  # overview 指标为产物原文
    audit = overview["data_audit"]
    assert audit["splits"]["test"]["rows"] == reported_raw["n_samples"]
    assert audit["checks"]["no_exact_text_overlap_across_splits"] is True
    prov = build_provenance(REAL_ROOT)
    assert prov["model_revision"] == reported_raw["metadata"]["revision"]
    assert (
        prov["run_config"]["encoder_fingerprint"]
        == reported_raw["metadata"]["encoder_fingerprint"]
    )
    for record in prov["files"]:
        path = REAL_ROOT / record["path"]
        if record["exists"]:
            assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert record["bytes"] == path.stat().st_size


@requires_real
def test_real_external_diagnostic_independent():
    ext = build_external_diagnostic(REAL_ROOT)
    assert ext["exists"] is True
    assert ext["summary"]["overall"]["n_samples"] == 985
    internal = ext["summary"]["internal_test_reference"]
    reported = json.loads(REAL_METRICS_PATH.read_text(encoding="utf-8"))
    # 域外诊断里引用的内部留出集指标必须与最终指标一致（同一口径，独立成块）
    assert internal["accuracy"] == reported["accuracy"]
    assert internal["ece"] == reported["ece"]


# --- server 纯函数（FastAPI 未安装也可运行） ----------------------------------------

_SERVER_PATH = REPO_ROOT / "visualization" / "server.py"


def _load_server_module():
    if not _SERVER_PATH.is_file():
        pytest.skip("visualization/server.py 不存在")
    spec = importlib.util.spec_from_file_location("ui_server_test_module", _SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ui_server = _load_server_module()

SAMPLE_CSV = "id,review\r\nR1,房间很干净\r\nR2,隔音很差\r\n"


def test_parse_upload_payload_ok():
    out = ui_server.parse_upload_payload(
        {"filename": "a.csv", "content": SAMPLE_CSV, "mode": "sample"}
    )
    assert out == {"filename": "a.csv", "content": SAMPLE_CSV, "mode": "sample"}


@pytest.mark.parametrize(
    "payload, match",
    [
        (None, "JSON 对象"),
        ([1, 2], "JSON 对象"),
        ({}, "缺少字段"),
        ({"filename": "a.csv", "content": SAMPLE_CSV}, "缺少字段"),
        ({"filename": "a.csv", "content": SAMPLE_CSV, "mode": "batch"}, "mode 只允许"),
        ({"filename": "a.csv", "content": "   ", "mode": "sample"}, "非空 CSV"),
        (
            {
                "filename": "a.csv",
                "content": "label,review\r\n1,文本\r\n",
                "mode": "sample",
            },
            "表头缺少必需列",
        ),
        (
            {"filename": "a.csv", "content": "id,review\r\n", "mode": "sample"},
            "没有数据行",
        ),
        (
            {"filename": "../evil.csv", "content": SAMPLE_CSV, "mode": "sample"},
            "路径分隔符",
        ),
        (
            {"filename": "a\\b.csv", "content": SAMPLE_CSV, "mode": "sample"},
            "路径分隔符",
        ),
        ({"filename": "", "content": SAMPLE_CSV, "mode": "sample"}, "非空字符串"),
    ],
)
def test_parse_upload_payload_errors(payload, match):
    with pytest.raises(ValueError, match=match):
        ui_server.parse_upload_payload(payload)


def test_parse_upload_payload_size_limit(monkeypatch):
    monkeypatch.setattr(ui_server, "MAX_CONTENT_BYTES", 10)
    with pytest.raises(ValueError, match="上限"):
        ui_server.parse_upload_payload(
            {"filename": "a.csv", "content": SAMPLE_CSV, "mode": "formal"}
        )


def test_parse_csv_text_bom_and_crlf():
    header, n_rows = ui_server.parse_csv_text("\ufeffid,review\r\nR1,ok\r\n")
    assert header == ["id", "review"]
    assert n_rows == 1


def test_new_run_id_format():
    assert re.fullmatch(r"run-\d{8}-\d{6}-[0-9a-f]{8}", ui_server.new_run_id())


def test_create_run_and_state(tmp_path):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "formal")
    run_dir = tmp_path / state["run_id"]
    # 字节级一致（不因读写换行转换而改变）
    assert (run_dir / "input.csv").read_bytes() == SAMPLE_CSV.encode("utf-8")
    stored = ui_server.read_run_state(run_dir)
    assert stored["status"] == "pending"
    assert stored["n_rows"] == 2
    assert stored["mode"] == "formal"
    assert (
        stored["input_sha256"] == hashlib.sha256(SAMPLE_CSV.encode("utf-8")).hexdigest()
    )
    assert stored["input_bytes"] == len(SAMPLE_CSV.encode("utf-8"))
    with pytest.raises(FileExistsError):
        ui_server.create_run(
            tmp_path, "a.csv", SAMPLE_CSV, "formal", run_id=state["run_id"]
        )
    with pytest.raises(ValueError, match="run_id 不合法"):
        ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "formal", run_id="../evil")


def test_update_run_state(tmp_path):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "sample")
    updated = ui_server.update_run_state(Path(state["run_dir"]), status="running")
    assert updated["status"] == "running"
    assert updated["mode"] == "sample"  # 合并而非覆盖
    assert ui_server.read_run_state(state["run_dir"])["status"] == "running"
    with pytest.raises(FileNotFoundError):
        ui_server.update_run_state(tmp_path / "nope", status="failed")


def test_safe_run_dir(tmp_path):
    assert ui_server.safe_run_dir(tmp_path, "run-1") == tmp_path / "run-1"
    with pytest.raises(ValueError, match="run_id 不合法"):
        ui_server.safe_run_dir(tmp_path, "../escape")
    with pytest.raises(ValueError, match="run_id 不合法"):
        ui_server.safe_run_dir(tmp_path, "a/b")


def test_resolve_download(tmp_path):
    run_dir = tmp_path / "run-x"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="kind 只允许"):
        ui_server.resolve_download(run_dir, "pdf")
    with pytest.raises(FileNotFoundError, match="output.csv"):
        ui_server.resolve_download(run_dir, "csv")
    (run_dir / "output.csv").write_text("id,pred_label\r\nR1,1\r\n", encoding="utf-8")
    path, name, media = ui_server.resolve_download(run_dir, "csv")
    assert path.is_file() and media == "text/csv" and name == "run-x_output.csv"
    with pytest.raises(FileNotFoundError):
        ui_server.resolve_download(run_dir, "meta")


def test_apply_worker_result_inline(tmp_path):
    out_csv = "id,pred_label,confidence,latency_ms\r\nR1,1,0.9,12.5\r\n"
    meta = {"avg_inference_ms": 12.5}
    status, summary, error = ui_server.apply_worker_result(
        tmp_path, {"ok": True, "output_csv": out_csv, "meta": meta}
    )
    assert status == "success" and error is None
    assert (tmp_path / "output.csv").read_bytes() == out_csv.encode("utf-8")
    assert (
        json.loads((tmp_path / "output.csv.meta.json").read_text(encoding="utf-8"))
        == meta
    )
    assert summary == {
        "n_rows": 1,
        "header": ["id", "pred_label", "confidence", "latency_ms"],
        "has_meta": True,
        "source": "inline",
    }
    assert (
        json.loads((tmp_path / "worker_response.json").read_text(encoding="utf-8"))[
            "ok"
        ]
        is True
    )


def test_apply_worker_result_meta_as_text(tmp_path):
    status, summary, _ = ui_server.apply_worker_result(
        tmp_path,
        {
            "output_csv": "id,pred_label\r\nR1,1\r\n",
            "meta": '{"avg_inference_ms": 5.0}',
        },
    )
    assert status == "success"
    assert summary["has_meta"] is True
    assert json.loads(
        (tmp_path / "output.csv.meta.json").read_text(encoding="utf-8")
    ) == {"avg_inference_ms": 5.0}


def test_apply_worker_result_copy_from_paths(tmp_path):
    src = tmp_path / "external_output.csv"
    src.write_bytes(b"id,pred_label\r\nR1,0\r\n")
    src_meta = tmp_path / "external_output.csv.meta.json"
    src_meta.write_bytes(b'{"n": 1}')
    status, summary, error = ui_server.apply_worker_result(
        tmp_path, {"output_path": str(src), "meta_path": str(src_meta)}
    )
    assert status == "success" and error is None
    assert (tmp_path / "output.csv").read_bytes() == src.read_bytes()  # 字节级一致
    assert (tmp_path / "output.csv.meta.json").read_bytes() == b'{"n": 1}'
    assert summary["source"] == "copy"


def test_apply_worker_result_preexisting_files(tmp_path):
    (tmp_path / "output.csv").write_text("id,pred_label\r\nR1,1\r\n", encoding="utf-8")
    status, summary, _ = ui_server.apply_worker_result(tmp_path, {"ok": True})
    assert status == "success" and summary["source"] == "worker_files"


def test_apply_worker_result_worker_error(tmp_path):
    status, summary, error = ui_server.apply_worker_result(
        tmp_path, {"ok": False, "error": "模型加载失败：快照缺失"}
    )
    assert status == "failed" and summary is None
    assert "模型加载失败" in error


def test_apply_worker_result_missing_artifacts(tmp_path):
    status, _, error = ui_server.apply_worker_result(tmp_path, {"ok": True, "hello": 1})
    assert status == "failed"
    assert "缺少预测产物" in error
    # worker_response.json 已留存便于排障
    assert (tmp_path / "worker_response.json").is_file()


REAL_RESPONSE_META_BYTES = b'{"topic": 1, "num_samples": 2, "avg_inference_ms": 16.0}'


def _real_shape_worker_files(tmp_path: Path) -> tuple[Path, Path, bytes]:
    """搭一个 worker 侧产物目录：csv 在非默认命名位置，meta 不在 <csv>.meta.json。"""
    worker_out = tmp_path / "worker_run"
    worker_out.mkdir(exist_ok=True)
    worker_csv = worker_out / "sample_input_output.csv"
    csv_bytes = (
        b"id,pred_label,confidence,latency_ms\r\n"
        b"SAMPLE1_01,1,0.9620,15.80\r\n"
        b"SAMPLE1_02,0,0.9510,16.10\r\n"
    )
    worker_csv.write_bytes(csv_bytes)
    worker_meta = worker_out / "run_meta_meta.json"
    worker_meta.write_bytes(REAL_RESPONSE_META_BYTES)
    return worker_csv, worker_meta, csv_bytes


def _real_shape_response(worker_csv: Path, worker_meta: Path, worker_out: Path) -> dict:
    """主代理核验的 inference_service 真实 POST /predict 成功响应形状。"""
    return {
        "run_id": "run-20261211-120000-abcd1234",
        "mode": "sample",
        "status": "ok",
        "input_filename": "sample_input.csv",
        "input_sha256": (
            "3cc705e1d9238901d07967aa746a9b1e117e02a2d61617f01d22dca39f9d33ce"
        ),
        "rows": 2,
        "paths": {
            "run_dir": str(worker_out),
            "input": str(worker_out / "sample_input.csv"),
            "csv": str(worker_csv),
            "meta": str(worker_meta),
            "run_meta": str(worker_out / "run_meta.json"),
        },
        "timing": {
            "format_validation_sec": 0.001,
            "inference_sec": 0.2,
            "total_wall_sec": 0.3,
        },
        "summary": {
            "meta_content": {"topic": 1, "num_samples": 2, "avg_inference_ms": 16.0},
            "model_reused": True,
        },
    }


def test_apply_worker_result_real_inference_service_shape(tmp_path):
    """真实响应形状：paths.csv/meta 字节复制，meta 必须来自 paths.meta。"""
    worker_csv, worker_meta, csv_bytes = _real_shape_worker_files(tmp_path)
    response = _real_shape_response(worker_csv, worker_meta, tmp_path / "worker_run")
    run_dir = tmp_path / "ui_run"
    run_dir.mkdir()
    status, summary, error = ui_server.apply_worker_result(run_dir, response)
    assert status == "success" and error is None
    out_csv = run_dir / "output.csv"
    out_meta = run_dir / "output.csv.meta.json"
    assert out_csv.read_bytes() == csv_bytes  # 字节级一致，未改写 worker 产物
    assert out_meta.read_bytes() == REAL_RESPONSE_META_BYTES  # 来自 paths.meta
    assert summary["n_rows"] == 2
    assert summary["header"] == ["id", "pred_label", "confidence", "latency_ms"]
    assert summary["has_meta"] is True
    assert summary["source"] == "paths"
    worker = summary["worker"]
    assert worker["run_id"] == "run-20261211-120000-abcd1234"
    assert worker["mode"] == "sample" and worker["status"] == "ok"
    assert worker["input_filename"] == "sample_input.csv"
    assert worker["rows"] == 2
    assert worker["timing"] == {
        "format_validation_sec": 0.001,
        "inference_sec": 0.2,
        "total_wall_sec": 0.3,
    }
    assert worker["summary"]["meta_content"]["avg_inference_ms"] == 16.0
    assert worker["summary"]["model_reused"] is True
    assert worker["paths"]["csv"] == str(worker_csv)


def test_apply_worker_result_paths_same_file_without_meta(tmp_path):
    """worker 已把 csv 写到 run 目录 output.csv 时不得因同路径复制崩溃；meta 缺失仍成功。"""
    out_csv = tmp_path / "output.csv"
    out_csv.write_bytes(b"id,pred_label\r\nR1,1\r\n")
    response = {"status": "ok", "paths": {"csv": str(out_csv)}}
    status, summary, error = ui_server.apply_worker_result(tmp_path, response)
    assert status == "success" and error is None
    assert summary["source"] == "paths"
    assert summary["has_meta"] is False
    assert out_csv.read_bytes() == b"id,pred_label\r\nR1,1\r\n"  # 未被破坏


def test_apply_worker_result_status_not_ok(tmp_path):
    """真实形状的失败响应（status != ok 且无产物）→ 可读失败信息。"""
    status, summary, error = ui_server.apply_worker_result(
        tmp_path, {"status": "error", "detail": "模型加载失败"}
    )
    assert status == "failed" and summary is None
    assert "status=error" in error and "模型加载失败" in error


def test_execute_run_real_shape_persists_worker_info(tmp_path, monkeypatch):
    """execute_run 全流程：真实响应形状 → run_state.summary.worker 透传到状态接口。"""
    state = ui_server.create_run(tmp_path, "sample_input.csv", SAMPLE_CSV, "sample")
    run_dir = Path(state["run_dir"])
    worker_csv, worker_meta, _csv_bytes = _real_shape_worker_files(tmp_path)
    response = _real_shape_response(worker_csv, worker_meta, tmp_path / "worker_run")
    response["run_id"] = state["run_id"]
    response["input_sha256"] = state["input_sha256"]
    response["summary"]["meta_content"] = {
        "num_samples": 2,
        "avg_inference_ms": 11.75,
    }

    def fake_call(
        payload, url=ui_server.WORKER_URL, timeout=ui_server.WORKER_TIMEOUT_S
    ):
        return response

    monkeypatch.setattr(ui_server, "call_worker", fake_call)
    result = ui_server.execute_run(state["run_dir"])
    assert result["status"] == "success"
    assert result["error"] is None
    assert result["summary"]["n_rows"] == 2
    worker = result["summary"]["worker"]
    assert worker["timing"]["total_wall_sec"] == 0.3
    assert worker["summary"]["meta_content"] == {
        "num_samples": 2,
        "avg_inference_ms": 11.75,
    }
    assert worker["summary"]["model_reused"] is True
    assert worker["mode"] == "sample"
    assert (run_dir / "output.csv").read_bytes() == worker_csv.read_bytes()
    # 状态接口透传 summary.worker 与产物存在性
    payload = ui_server.status_payload(run_dir)
    assert payload["status"] == "success"
    assert payload["summary"]["worker"]["timing"]["inference_sec"] == 0.2
    assert payload["files"]["output.csv"]["exists"] is True
    assert payload["files"]["output.csv.meta.json"]["exists"] is True


def test_worker_error_message():
    refused = ui_server.worker_error_message(ConnectionRefusedError())
    assert "推理服务未启动" in refused and "8766" in refused
    timed_out = ui_server.worker_error_message(TimeoutError())
    assert "超时" in timed_out
    other = ui_server.worker_error_message(OSError("boom"))
    assert "连接失败" in other


def test_call_worker_connection_refused():
    with pytest.raises(ui_server.WorkerCallError, match="未启动|连接失败"):
        ui_server.call_worker({"a": 1}, url="http://127.0.0.1:1/predict", timeout=3.0)


def test_execute_run_success(tmp_path, monkeypatch):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "sample")
    captured = {}

    def fake_call(
        payload, url=ui_server.WORKER_URL, timeout=ui_server.WORKER_TIMEOUT_S
    ):
        captured.update(payload)
        return {
            "output_csv": "id,pred_label,confidence,latency_ms\r\nR1,1,0.90,12.5\r\nR2,0,0.80,11.0\r\n",
            "meta": {"avg_inference_ms": 11.75, "num_samples": 2},
        }

    monkeypatch.setattr(ui_server, "call_worker", fake_call)
    result = ui_server.execute_run(state["run_dir"])
    assert result["status"] == "success"
    assert result["summary"]["n_rows"] == 2
    assert result["summary"]["has_meta"] is True
    assert result["error"] is None
    assert result["started_at"] and result["finished_at"]
    assert set(captured) == {
        "filename",
        "content",
        "mode",
        "run_id",
        "input_path",
        "output_dir",
    }
    assert captured["content"] == SAMPLE_CSV
    assert captured["mode"] == "sample"
    assert Path(captured["output_dir"]) == Path(state["run_dir"])


def test_execute_run_worker_down(tmp_path, monkeypatch):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "formal")

    def refused(payload, url=ui_server.WORKER_URL, timeout=ui_server.WORKER_TIMEOUT_S):
        raise ui_server.WorkerCallError(
            ui_server.worker_error_message(ConnectionRefusedError())
        )

    monkeypatch.setattr(ui_server, "call_worker", refused)
    result = ui_server.execute_run(state["run_dir"])
    assert result["status"] == "failed"
    assert "推理服务未启动" in result["error"]
    assert result["summary"] is None
    assert result["started_at"] and result["finished_at"]


def test_execute_run_unexpected_error(tmp_path, monkeypatch):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "sample")

    def broken(payload, url=ui_server.WORKER_URL, timeout=ui_server.WORKER_TIMEOUT_S):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(ui_server, "call_worker", broken)
    result = ui_server.execute_run(state["run_dir"])
    assert result["status"] == "failed"
    assert "界面服务内部错误" in result["error"] and "RuntimeError" in result["error"]


def test_status_payload(tmp_path):
    assert ui_server.status_payload(tmp_path / "nope") is None
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "sample")
    payload = ui_server.status_payload(state["run_dir"])
    assert payload["run_id"] == state["run_id"]
    assert payload["status"] == "pending"
    assert payload["files"]["input.csv"]["exists"] is True
    assert payload["files"]["output.csv"]["exists"] is False
    assert payload["downloads"]["csv"] == (
        f"/api/runs/{state['run_id']}/download?kind=csv"
    )
    assert payload["status_url"] == f"/api/runs/{state['run_id']}"
    assert "elapsed_sec" not in payload
    ui_server.update_run_state(
        state["run_dir"], status="running", started_at=ui_server._now_iso()
    )
    running = ui_server.status_payload(state["run_dir"])
    assert running["status"] == "running"
    assert running["elapsed_sec"] >= 0.0


def test_reconcile_stale_runs(tmp_path):
    stale = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "formal")
    ui_server.update_run_state(
        stale["run_dir"], status="running", server_pid=os.getpid() + 100000
    )
    mine = ui_server.create_run(tmp_path, "b.csv", SAMPLE_CSV, "sample")
    marked = ui_server.reconcile_stale_runs(tmp_path)
    assert marked == [stale["run_id"]]
    assert ui_server.read_run_state(stale["run_dir"])["status"] == "interrupted"
    assert "重启" in ui_server.read_run_state(stale["run_dir"])["error"]
    assert ui_server.read_run_state(mine["run_dir"])["status"] == "pending"
    assert ui_server.reconcile_stale_runs(tmp_path / "missing") == []


# --- GET /api/runs 运行历史列表（纯函数 + 路由回归） --------------------------------


def _write_history_run(tmp_path: Path, run_id: str, **overrides) -> Path:
    """直接写入一个 run_state.json（可控 created_at 等字段，便于排序断言）。"""
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    state = {
        "schema": ui_server.RUN_STATE_SCHEMA,
        "run_id": run_id,
        "mode": "sample",
        "filename": "a.csv",
        "status": "success",
        "created_at": "2026-12-11T10:00:00.000+08:00",
        "server_pid": os.getpid(),
        "n_rows": 2,
        "input_sha256": "0" * 64,
        "input_bytes": 40,
        "summary": None,
        "error": None,
        "started_at": None,
        "finished_at": None,
    }
    state.update(overrides)
    ui_server.write_run_state(run_dir, state)
    return run_dir


def test_list_runs_sorted_desc_and_fields(tmp_path):
    """按创建时间倒序；created_at 缺失回退 started_at，全缺排最后；缺状态目录跳过。"""
    _write_history_run(
        tmp_path,
        "run-old",
        filename="old.csv",
        mode="formal",
        status="failed",
    )  # 默认 created_at = 10:00:00
    _write_history_run(tmp_path, "run-mid", created_at="2026-12-11T11:00:00.000+08:00")
    _write_history_run(tmp_path, "run-new", created_at="2026-12-11T12:00:00.000+08:00")
    _write_history_run(
        tmp_path,
        "run-nocreate",
        created_at=None,
        started_at="2026-12-11T13:00:00.000+08:00",
    )
    _write_history_run(tmp_path, "run-notime", created_at=None, started_at=None)
    (tmp_path / "run-nostate").mkdir()  # 缺 run_state.json：跳过
    result = ui_server.list_runs(tmp_path)
    assert set(result) == {"items"}
    assert [it["run_id"] for it in result["items"]] == [
        "run-nocreate",
        "run-new",
        "run-mid",
        "run-old",
        "run-notime",
    ]
    first = result["items"][0]
    assert set(first) == {
        "run_id",
        "mode",
        "filename",
        "status",
        "created_at",
        "timing",
        "summary",
    }
    # created_at 回退 started_at
    assert first["created_at"] == "2026-12-11T13:00:00.000+08:00"
    last = result["items"][-1]
    assert last["created_at"] is None  # 两个时间戳都缺失 → None，排最后
    old = next(it for it in result["items"] if it["run_id"] == "run-old")
    assert old["filename"] == "old.csv"
    assert old["mode"] == "formal" and old["status"] == "failed"
    # 当前版本 run_state 无顶层 timing / summary 为 None：实际字段原样透传
    assert old["timing"] is None and old["summary"] is None
    json.dumps(result, ensure_ascii=False)  # 可 JSON 序列化（前端直接消费）


def test_list_runs_limit_default_and_cap(tmp_path):
    """默认 20 条；显式 limit 截断；超过 100 截断到 100；非法 limit 报 ValueError。"""
    for i in range(110):
        minute, second = divmod(i, 60)
        _write_history_run(
            tmp_path,
            f"run-{i:03d}",
            created_at=f"2026-12-11T10:{minute:02d}:{second:02d}.000+08:00",
        )
    result = ui_server.list_runs(tmp_path)
    assert len(result["items"]) == ui_server.RUNS_LIST_DEFAULT_LIMIT == 20
    assert result["items"][0]["run_id"] == "run-109"
    assert result["items"][-1]["run_id"] == "run-090"
    assert [it["run_id"] for it in ui_server.list_runs(tmp_path, limit=3)["items"]] == [
        "run-109",
        "run-108",
        "run-107",
    ]
    capped = ui_server.list_runs(tmp_path, limit=500)["items"]
    assert len(capped) == ui_server.RUNS_LIST_MAX_LIMIT == 100
    assert capped[0]["run_id"] == "run-109" and capped[-1]["run_id"] == "run-010"
    for bad in (0, -1, "3", 1.5, True):
        with pytest.raises(ValueError, match="limit"):
            ui_server.list_runs(tmp_path, limit=bad)


def test_list_runs_missing_root_or_states(tmp_path):
    """目录缺失 / 空目录 / runs_root 是文件 → 空列表；缺状态的子目录跳过。"""
    assert ui_server.list_runs(tmp_path / "no-such-dir") == {"items": []}
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ui_server.list_runs(empty) == {"items": []}
    a_file = tmp_path / "not-a-dir"
    a_file.write_text("x", encoding="utf-8")
    assert ui_server.list_runs(a_file) == {"items": []}
    root = tmp_path / "runs"
    root.mkdir()
    _write_history_run(root, "run-ok")
    (root / "run-empty-dir").mkdir()
    result = ui_server.list_runs(root)
    assert [it["run_id"] for it in result["items"]] == ["run-ok"]


def test_list_runs_skips_corrupted_records_with_log(tmp_path, caplog):
    """损坏记录（非法 JSON / 非 JSON 对象）跳过并记 warning，不影响其余记录。"""
    _write_history_run(tmp_path, "run-good-1")
    bad_json = tmp_path / "run-bad-json"
    bad_json.mkdir()
    (bad_json / "run_state.json").write_text("{oops not json", encoding="utf-8")
    bad_shape = tmp_path / "run-bad-shape"
    bad_shape.mkdir()
    (bad_shape / "run_state.json").write_text('["not", "a", "dict"]', encoding="utf-8")
    _write_history_run(
        tmp_path, "run-good-2", created_at="2026-12-11T09:00:00.000+08:00"
    )
    with caplog.at_level(logging.WARNING):
        result = ui_server.list_runs(tmp_path)
    assert [it["run_id"] for it in result["items"]] == ["run-good-1", "run-good-2"]
    assert "run-bad-json" in caplog.text
    assert "run-bad-shape" in caplog.text
    assert "跳过损坏的运行记录" in caplog.text


def test_list_runs_passthrough_real_worker_fields(tmp_path):
    """真实 worker 字段透传：summary.worker（timing / model_reused）与顶层 timing 原样保留。

    worker_info 用与 apply_worker_result 相同的 _worker_info_from_response
    从真实 inference_service 响应形状提取；list_runs 不得裁剪或改写任何字段。
    """
    worker_csv, worker_meta, _csv_bytes = _real_shape_worker_files(tmp_path)
    response = _real_shape_response(worker_csv, worker_meta, tmp_path / "worker_run")
    summary = {
        "n_rows": 2,
        "header": ["id", "pred_label", "confidence", "latency_ms"],
        "has_meta": True,
        "source": "paths",
        "worker": ui_server._worker_info_from_response(response),
    }
    timing = {"wall_sec": 0.9}
    run_dir = _write_history_run(
        tmp_path,
        "run-real",
        summary=summary,
        timing=timing,
        started_at="2026-12-11T10:00:00.000+08:00",
        finished_at="2026-12-11T10:00:05.000+08:00",
    )
    item = ui_server.list_runs(tmp_path)["items"][0]
    assert item["summary"] == summary  # 整个 summary（含 worker）原样透传
    assert item["summary"]["worker"]["timing"]["total_wall_sec"] == 0.3
    assert item["summary"]["worker"]["timing"]["inference_sec"] == 0.2
    # 前端比较耗时与 model_reused 的关键字段不被裁剪
    assert item["summary"]["worker"]["summary"]["model_reused"] is True
    assert (
        item["summary"]["worker"]["summary"]["meta_content"]["avg_inference_ms"] == 16.0
    )
    assert item["summary"]["worker"]["paths"]["csv"] == str(worker_csv)
    assert item["timing"] == timing  # 顶层 timing 存在时原样透传
    # 只读：调用前后 run_state.json 字节不变
    state_path = run_dir / "run_state.json"
    before = state_path.read_bytes()
    ui_server.list_runs(tmp_path)
    assert state_path.read_bytes() == before


def test_all_row_numeric_fields_json_safe():
    """增强行与 build_* 返回值必须是可 JSON 序列化的纯数据（前端直接消费）。"""
    for r in synthetic_rows():
        assert r["id"] in json.dumps(r, ensure_ascii=False)
    if REAL_METRICS_PATH.is_file():
        json.dumps(build_overview(REAL_ROOT), ensure_ascii=False)
        json.dumps(build_provenance(REAL_ROOT), ensure_ascii=False)
        json.dumps(build_analysis(REAL_ROOT), ensure_ascii=False)
        json.dumps(build_predictions(REAL_ROOT), ensure_ascii=False)
        json.dumps(build_external_diagnostic(REAL_ROOT), ensure_ascii=False)


def test_datetime_parse_roundtrip_of_run_timestamps(tmp_path):
    state = ui_server.create_run(tmp_path, "a.csv", SAMPLE_CSV, "sample")
    stored = ui_server.read_run_state(state["run_dir"])
    parsed = datetime.fromisoformat(stored["created_at"])
    assert parsed.tzinfo is not None


# --- POST /api/runs 路由回归（需 fastapi/httpx，缺失即 skip） -----------------------


def _packages_available(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


requires_fastapi = pytest.mark.skipif(
    not _packages_available("fastapi", "httpx"),
    reason="未安装 fastapi/httpx：TestClient 回归测试在装好依赖的验收环境运行",
)


@requires_fastapi
def test_post_runs_accepts_json_body_202_not_422(monkeypatch, tmp_path):
    """回归：request 注解必须解析为 HTTP Request。

    曾因 ``Request`` 在 create_app 局部作用域导入、注解字符串无法在模块
    ``__globals__`` 解析，FastAPI 把 request 当必填 query 参数 → 422
    ``{"loc": ["query", "request"]}``。修复后合法 JSON 上传应返回 202。
    """
    from fastapi.testclient import TestClient

    monkeypatch.setattr(ui_server, "_RUNS_ROOT", tmp_path / "ui_runs")

    def refused(payload, url=ui_server.WORKER_URL, timeout=ui_server.WORKER_TIMEOUT_S):
        # 确定性失败：不接受真实网络调用（避免触碰可能在运行的推理服务/GPU）
        raise ui_server.WorkerCallError(
            ui_server.worker_error_message(ConnectionRefusedError())
        )

    monkeypatch.setattr(ui_server, "call_worker", refused)
    client = TestClient(ui_server.create_app())
    resp = client.post(
        "/api/runs",
        json={"filename": "a.csv", "content": SAMPLE_CSV, "mode": "sample"},
    )
    body = resp.json()
    assert resp.status_code != 422, body  # 复现点：bug 时 422 missing query "request"
    assert resp.status_code == 202, body
    assert body["status"] == "pending"
    assert body["status_url"] == f"/api/runs/{body['run_id']}"
    assert body["n_rows"] == 2
    assert (
        body["input_sha256"] == hashlib.sha256(SAMPLE_CSV.encode("utf-8")).hexdigest()
    )
    # 运行目录确实建在（被 monkeypatch 的）runs 根下
    assert (tmp_path / "ui_runs" / body["run_id"] / "input.csv").is_file()


@requires_fastapi
def test_post_runs_invalid_json_returns_readable_400(monkeypatch, tmp_path):
    """同一路由的非法 JSON 请求体：400 + 可读错误（而非 422 query 缺参）。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(ui_server, "_RUNS_ROOT", tmp_path / "ui_runs")
    client = TestClient(ui_server.create_app())
    resp = client.post(
        "/api/runs",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert "error" in body and "JSON" in body["error"]


@requires_fastapi
def test_get_runs_list_route_sorted_limit_and_missing_root(monkeypatch, tmp_path):
    """GET /api/runs 路由：倒序列表、limit 参数、非法 limit 400、缺失目录 200 空列表。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(ui_server, "_RUNS_ROOT", tmp_path / "ui_runs")
    runs_root = tmp_path / "ui_runs"
    for i, ts in enumerate(
        [
            "2026-12-11T10:00:00.000+08:00",
            "2026-12-11T11:00:00.000+08:00",
            "2026-12-11T12:00:00.000+08:00",
        ]
    ):
        run_dir = runs_root / f"run-{i}"
        run_dir.mkdir(parents=True)
        ui_server.write_run_state(
            run_dir,
            {
                "run_id": f"run-{i}",
                "mode": "sample",
                "filename": "a.csv",
                "status": "success",
                "created_at": ts,
                "summary": None,
            },
        )
    client = TestClient(ui_server.create_app())
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert [it["run_id"] for it in items] == ["run-2", "run-1", "run-0"]
    assert set(items[0]) == {
        "run_id",
        "mode",
        "filename",
        "status",
        "created_at",
        "timing",
        "summary",
    }
    resp = client.get("/api/runs?limit=2")
    assert [it["run_id"] for it in resp.json()["items"]] == ["run-2", "run-1"]
    resp = client.get("/api/runs?limit=0")
    assert resp.status_code == 400
    assert "limit" in resp.json()["error"]
    # 目录缺失 → 200 空列表（而非 404/500），前端运行历史视图可直接渲染
    monkeypatch.setattr(ui_server, "_RUNS_ROOT", tmp_path / "missing")
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    assert resp.json() == {"items": []}
