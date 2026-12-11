"""pk_check 预检与汇总逻辑的单元测试（不加载模型、不启动服务、不联网）。

覆盖：输入 CSV 预检（编码/列/行数/id 唯一与字符串保留/空评论计数）、
资产预检、输出 id 逐字比对（前导零丢失）、跨次一致性、耗时汇总与
可读摘要渲染。服务子进程与真实 GPU 不在测试范围。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

# 追加而非前置：扁平布局下 src/ 已是顶层模块，scripts/ 内有同名 predict.py，
# 前置会让后续测试误导入 scripts/predict.py。
sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))

from pk_check import (  # ty: ignore[import-not-found]
    ASSET_FILES,
    OUTPUT_COLUMNS,
    PkCheckError,
    aggregate_runs,
    build_readable_summary,
    check_assets,
    check_input_csv,
    compare_runs,
    fixed_revision,
    parse_predict_stdout,
    read_input_ids,
    reuse_mismatches,
)


def write_input_csv(path: Path, body: str, bom: bool = False) -> Path:
    """按提交输入格式写 CSV（默认无 BOM；bom=True 模拟 UTF-8-BOM 文件）。"""
    encoding = "utf-8-sig" if bom else "utf-8"
    path.write_text("id,review\n" + body, encoding=encoding)
    return path


def write_output_csv(path: Path, rows: list[tuple[str, str, str]], lats=None) -> Path:
    """按提交输出格式写 CSV（带 BOM，与 write_submission 一致）。"""
    lats = lats or ["1.0"] * len(rows)
    lines = [",".join(OUTPUT_COLUMNS)]
    for (id_, label, conf), lat in zip(rows, lats):
        lines.append(f"{id_},{label},{conf},{lat}")
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8-sig"))
    return path


# ---------------------------------------------------------------- 输入预检


def test_check_input_csv_ok_counts_rows_and_empty_reviews(tmp_path):
    p = write_input_csv(tmp_path / "in.csv", "S1,房间不错\nS2,\nS3,  \n")
    report = check_input_csv(p)
    assert report["rows"] == 3
    assert report["empty_reviews"] == 2  # 空字段与纯空白都算空评论
    assert report["ids_unique"] is True
    assert report["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_check_input_csv_accepts_bom(tmp_path):
    p = write_input_csv(tmp_path / "bom.csv", "S1,好\n", bom=True)
    report = check_input_csv(p)
    assert report["rows"] == 1 and report["empty_reviews"] == 0


def test_check_input_csv_missing_file(tmp_path):
    with pytest.raises(PkCheckError, match="不存在"):
        check_input_csv(tmp_path / "nope.csv")


def test_check_input_csv_rejects_non_utf8(tmp_path):
    p = tmp_path / "gbk.csv"
    p.write_bytes("id,review\nS1,房间不错\n".encode("gbk"))
    with pytest.raises(PkCheckError, match="UTF-8"):
        check_input_csv(p)


def test_check_input_csv_rejects_wrong_columns(tmp_path):
    p = write_input_csv(tmp_path / "cols.csv", "S1,好\n")
    p.write_text("id,text\nS1,好\n", encoding="utf-8")
    with pytest.raises(PkCheckError, match="列必须固定"):
        check_input_csv(p)

    p.write_text("id,review,extra\nS1,好,x\n", encoding="utf-8")
    with pytest.raises(PkCheckError, match="列必须固定"):
        check_input_csv(p)


def test_check_input_csv_rejects_empty_file(tmp_path):
    p = write_input_csv(tmp_path / "empty.csv", "")
    with pytest.raises(PkCheckError, match="没有任何数据行"):
        check_input_csv(p)


def test_check_input_csv_rejects_duplicate_id(tmp_path):
    p = write_input_csv(tmp_path / "dup.csv", "S1,好\nS2,差\nS1,又好\n")
    with pytest.raises(PkCheckError, match="重复 id"):
        check_input_csv(p)


def test_check_input_csv_rejects_leading_zero_id_drift(tmp_path):
    """纯数字 id 带前导零：pandas 解析会丢失前导零，预检必须直接报错。"""
    p = write_input_csv(tmp_path / "zero.csv", "0007,好\n0012,差\n")
    with pytest.raises(PkCheckError, match="前导零.*0007") as excinfo:
        check_input_csv(p)
    assert "'0007' → '7'" in str(excinfo.value)


def test_check_input_csv_allows_numeric_ids_without_leading_zeros(tmp_path):
    """无前导零的纯数字 id 逐字等价（'1' 解析回 '1'），不应误报。"""
    p = write_input_csv(tmp_path / "num.csv", "1,好\n2,差\n120,一般\n")
    report = check_input_csv(p)
    assert report["rows"] == 3 and report["empty_reviews"] == 0


def test_read_input_ids_verbatim_with_bom(tmp_path):
    p = write_input_csv(tmp_path / "ids.csv", "0001,好\n0010,差\n", bom=True)
    assert read_input_ids(p) == ["0001", "0010"]


# ---------------------------------------------------------------- 资产预检


def make_fake_repo(tmp_path: Path) -> Path:
    for rel in ASSET_FILES:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"asset-" + rel.encode("utf-8"))
    snapshot = (
        tmp_path
        / "artifacts/hf_cache/models--convaiinnovations--laya-multilingual/snapshots"
        / fixed_revision()
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "encoder").mkdir()
    (snapshot / "encoder" / "weights.bin").write_bytes(b"w")
    return tmp_path


def test_check_assets_found_with_sha256(tmp_path):
    repo = make_fake_repo(tmp_path)
    reports = check_assets(repo)
    by_name = {r["name"]: r for r in reports}
    assert len(reports) == len(ASSET_FILES) + 1  # 文件资产 + 快照目录
    expected = hashlib.sha256(b"asset-artifacts/final/laya/head.pt").hexdigest()
    assert by_name["artifacts/final/laya/head.pt"]["sha256"] == expected
    snapshot = by_name[f"revision 快照 {fixed_revision()}"]
    assert snapshot["files"] == 2  # config.json + encoder/weights.bin


def test_check_assets_missing_file_reports_name(tmp_path):
    repo = make_fake_repo(tmp_path)
    (repo / "artifacts/final/baseline/baseline_tfidf_logreg.joblib").unlink()
    with pytest.raises(PkCheckError, match="baseline_tfidf_logreg") as excinfo:
        check_assets(repo)
    assert "head.pt" not in str(excinfo.value)  # 只报缺失项


def test_check_assets_missing_snapshot(tmp_path):
    repo = make_fake_repo(tmp_path)
    shutil.rmtree(repo / "artifacts/hf_cache")
    with pytest.raises(PkCheckError, match="快照|snapshots"):
        check_assets(repo)


# ---------------------------------------------------------------- 跨次一致与 ID 逐字


def test_compare_runs_consistent_and_verbatim(tmp_path):
    inp = write_input_csv(tmp_path / "in.csv", "S1,好\nS2,差\n")
    rows = [("S1", "1", "0.9"), ("S2", "0", "0.8")]
    a = write_output_csv(tmp_path / "run_1.csv", rows, ["1.0", "2.0"])
    b = write_output_csv(
        tmp_path / "run_2.csv", rows, ["1.5", "2.5"]
    )  # latency 允许不同
    report = compare_runs(inp, [a, b])
    assert report["consistent"] is True
    assert report["ids_verbatim_ok"] is True
    assert report["leading_zero_loss"] is False
    assert report["problems"] == []


def test_compare_runs_detects_label_drift(tmp_path):
    inp = write_input_csv(tmp_path / "in.csv", "S1,好\nS2,差\n")
    a = write_output_csv(
        tmp_path / "run_1.csv", [("S1", "1", "0.9"), ("S2", "0", "0.8")]
    )
    b = write_output_csv(
        tmp_path / "run_2.csv", [("S1", "0", "0.9"), ("S2", "0", "0.8")]
    )
    report = compare_runs(inp, [a, b])
    assert report["consistent"] is False
    assert any("第 1 行" in p for p in report["problems"])


def test_compare_runs_confidence_drift_counts_as_inconsistent(tmp_path):
    inp = write_input_csv(tmp_path / "in.csv", "S1,好\n")
    a = write_output_csv(tmp_path / "run_1.csv", [("S1", "1", "0.900000")])
    b = write_output_csv(tmp_path / "run_2.csv", [("S1", "1", "0.900001")])
    report = compare_runs(inp, [a, b])
    assert report["consistent"] is False


def test_compare_runs_reports_leading_zero_loss(tmp_path):
    """输出 id 丢前导零：必须标记 leading_zero_loss，不得静默通过。"""
    inp = write_input_csv(tmp_path / "in.csv", "0007,好\n0008,差\n")
    a = write_output_csv(tmp_path / "run_1.csv", [("7", "1", "0.9"), ("8", "0", "0.8")])
    report = compare_runs(inp, [a])
    assert report["ids_verbatim_ok"] is False
    assert report["leading_zero_loss"] is True
    assert any("0007" in p for p in report["problems"])


def test_compare_runs_detects_id_order_swap(tmp_path):
    inp = write_input_csv(tmp_path / "in.csv", "S1,好\nS2,差\n")
    a = write_output_csv(
        tmp_path / "run_1.csv", [("S2", "0", "0.8"), ("S1", "1", "0.9")]
    )
    report = compare_runs(inp, [a])
    assert report["ids_verbatim_ok"] is False
    assert report["leading_zero_loss"] is False  # 乱序不是前导零问题
    assert any("第 1 行" in p for p in report["problems"])


def test_compare_runs_detects_row_count_mismatch(tmp_path):
    inp = write_input_csv(tmp_path / "in.csv", "S1,好\nS2,差\n")
    a = write_output_csv(tmp_path / "run_1.csv", [("S1", "1", "0.9")])
    report = compare_runs(inp, [a])
    assert report["ids_verbatim_ok"] is False
    assert any("行数" in p for p in report["problems"])


# ---------------------------------------------------------------- 汇总逻辑


def _run_record(index: int) -> dict:
    return {
        "index": index,
        "total_wall_sec": index * 1.0,
        "inference_sec": 0.1 * index,
        "avg_inference_ms": 10.0 * index,
        "latency_p50_ms": 9.0 * index,
        "latency_p95_ms": 12.0 * index,
    }


def test_aggregate_runs_mean_and_max_exclude_failed():
    runs = [_run_record(1), _run_record(2), {"index": 3, "error": "boom"}]
    agg = aggregate_runs(runs)
    assert agg["runs_total"] == 3 and agg["runs_ok"] == 2
    assert agg["avg_inference_ms_mean"] == 15.0  # (10 + 20) / 2
    assert agg["avg_inference_ms_max"] == 20.0
    assert agg["latency_p95_ms_mean"] == 18.0
    assert agg["total_wall_sec_max"] == 2.0


def test_aggregate_runs_empty_and_all_failed():
    assert aggregate_runs([]) == {"runs_total": 0, "runs_ok": 0}
    agg = aggregate_runs([{"index": 1, "error": "x"}])
    assert agg == {"runs_total": 1, "runs_ok": 0}


def _base_summary() -> dict:
    return {
        "schema": "pk_acceptance_summary_v1",
        "out_dir": "artifacts/pk_acceptance/stamp",
        "repeat": 3,
        "device": "cuda",
        "cuda_graph": True,
        "input": {"path": "in.csv", "rows": 10, "empty_reviews": 0},
        "assets": [{"name": "artifacts/final/laya/head.pt"}],
        "runtime": {
            "python": "3.13.0",
            "torch": "2.11.0+cu128",
            "laya": "0.4.12",
            "cuda_available": True,
        },
        "service": {
            "reused": False,
            "device": "cuda",
            "cuda_graph": True,
            "accel_mode": "graph",
            "start_elapsed_sec": 8.2,
            "model_load_sec": 3.1,
            "warmup_sec": 1.2,
            "cuda_graph_capture_sec": 0.5,
        },
        "runs": [_run_record(1)],
        "aggregate": {},
        "checks": {
            "repeat_consistency": {"ok": True, "problems": []},
            "format_check": {"ok": True},
            "ids_verbatim": {"ok": True, "leading_zero_loss": False},
        },
        "errors": [],
        "passed": True,
    }


def test_build_readable_summary_pass_contains_key_facts():
    text = build_readable_summary(_base_summary())
    assert "验收通过" in text
    assert "torch 2.11.0+cu128" in text
    assert "脚本启动" in text and "accel_mode=graph" in text
    assert "P50 9.0ms" in text and "P95 12.0ms" in text
    assert "格式检查(evaluate_sample --check-only): 通过" in text
    assert "逐字一致: 通过" in text


def test_build_readable_summary_failure_lists_errors_and_zero_loss_flag():
    summary = _base_summary()
    summary["passed"] = False
    summary["errors"] = ["输出 id 与输入无法逐字一致（前导零丢失）"]
    summary["checks"]["ids_verbatim"] = {"ok": False, "leading_zero_loss": True}
    text = build_readable_summary(summary)
    assert "验收未通过" in text
    assert "前导零丢失" in text
    assert "输出 id 与输入无法逐字一致" in text


def test_build_readable_summary_failed_run_line():
    summary = _base_summary()
    summary["runs"] = [{"index": 2, "error": "第 2 次预测超时"}]
    text = build_readable_summary(summary)
    assert "运行 2: 失败" in text and "超时" in text


# ---------------------------------------------------------------- 其他纯函数


def test_parse_predict_stdout_strips_marker():
    payload = {"run_id": "r1", "rows": 10, "paths": {"csv": "a.csv"}}
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\nPREDICT REMOTE OK\n"
    assert parse_predict_stdout(text) == payload


def test_parse_predict_stdout_rejects_garbage():
    with pytest.raises(PkCheckError, match="JSON"):
        parse_predict_stdout("no json here\n")


def test_reuse_mismatches_device_graph_and_batch():
    ok_info = {"device": "cuda", "cuda_graph_enabled": True, "batch_size": 1}
    assert reuse_mismatches(ok_info, "cuda", True) == []
    cpu_info = {"device": "cpu", "cuda_graph_enabled": False, "batch_size": 2}
    mismatches = reuse_mismatches(cpu_info, "cuda", True)
    assert len(mismatches) == 3
    assert any("device" in m for m in mismatches)
    assert any("cuda_graph" in m for m in mismatches)
    assert any("batch_size" in m for m in mismatches)
