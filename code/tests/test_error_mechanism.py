"""假阳性 clause occlusion 机制的单元测试（mock 预测，不加载模型、不联网）。

覆盖：分句（标点保留/空白丢弃/无标点残段）、线索计数与最强正向分句、
转折标记定位（长短标记去重/最后一个）、变体构造与 N/A 语义、FP 加载、
run_mechanism 逐行结果、逐变体汇总（N/A 不进分母）、四个关键指标、
原文复现复核、dumbbell 数据、README/JSON/CSV/PNG 产物。
真实 GPU 推理不在测试范围（build_gpu_predict_fn 由 --device 实跑覆盖）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# 追加而非前置：扁平布局下 src/ 已是顶层模块，scripts/ 内有同名 predict.py，
# 前置会让后续测试误导入 scripts/predict.py。
sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_error_mechanism import (  # ty: ignore[import-not-found]
    NEGATIVE_CUES,
    OCCLUSION_VARIANTS,
    POSITIVE_CUES,
    RECHECK_PROB_TOLERANCE,
    VARIANT_DROP_ADVERSATIVE_TAIL,
    VARIANT_DROP_POSITIVE,
    VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY,
    VARIANT_KEEP_POSITIVE_ONLY,
    VARIANT_ORIGINAL,
    MechanismCase,
    adversative_tail,
    aggregate_variant,
    build_arg_parser,
    build_cases_payload,
    build_key_metrics,
    build_mechanism_case,
    build_readme,
    build_summary,
    count_cues,
    drop_substring,
    dumbbell_data,
    find_last_adversative,
    load_false_positive_cases,
    run_mechanism,
    select_flip_examples,
    split_clauses,
    strongest_positive_clause,
    verify_original_reproduction,
    write_outputs,
)

REVIEW_A = "房间干净，位置也很好，但是服务太差，性价比不高。"
REVIEW_B = "前台态度冷淡。"


def make_case_a(case_index=0, recorded_prob=0.9) -> MechanismCase:
    return build_mechanism_case(case_index, "test-1", REVIEW_A, 0, recorded_prob, 1)


def make_case_b(case_index=1, recorded_prob=0.85) -> MechanismCase:
    return build_mechanism_case(case_index, "test-2", REVIEW_B, 0, recorded_prob, 1)


def make_mock_predict_fn(prob_by_text: dict[str, float]):
    """mock 预测器：按精确文本查表返回 prob_positive（不触碰模型）。"""

    def predict_fn(texts):
        unknown = [t for t in texts if t not in prob_by_text]
        assert not unknown, f"mock 未配置文本: {unknown}"
        return np.array([prob_by_text[t] for t in texts], dtype=float)

    return predict_fn


# ---------------------------------------------------------------------------
# 分句


def test_split_clauses_keeps_punctuation():
    assert split_clauses("A不错，B太差。") == ["A不错，", "B太差。"]


def test_split_clauses_english_and_mixed_punctuation():
    assert split_clauses("Good!Bad;Ugly,ok?") == ["Good!", "Bad;", "Ugly,", "ok?"]


def test_split_clauses_no_delimiter_keeps_tail():
    assert split_clauses("凑合着住吧") == ["凑合着住吧"]


def test_split_clauses_empty_and_whitespace_only():
    assert split_clauses("") == []
    assert split_clauses("不错。   ") == ["不错。"]


def test_split_clauses_roundtrip_join_equals_original():
    texts = [REVIEW_A, "不错。很好！但是差；可惜。", "中途标点，不断。"]
    for text in texts:
        assert "".join(split_clauses(text)) == text


def test_split_clauses_ellipsis_each_char_terminates():
    # 规则即定义：单字符分隔逐字触发；"……" 会产生独立省略号分句，
    # 该分句正向计数为 0，永远不会被选为最强正向分句。
    assert split_clauses("好……但是差。") == ["好…", "…", "但是差。"]


# ---------------------------------------------------------------------------
# 线索计数与最强正向分句


def test_count_cues_counts_each_cue():
    assert count_cues("干净整洁方便", POSITIVE_CUES) == 3
    assert count_cues("太差很烂", NEGATIVE_CUES) == 2


def test_strongest_positive_clause_max_and_tie_earliest():
    assert strongest_positive_clause(["服务差。", "很好。", "干净。"]) == 1
    assert strongest_positive_clause(["很好，", "干净。"]) == 0  # 并列取最早


def test_strongest_positive_clause_none_when_no_hit():
    assert strongest_positive_clause(["前台冷淡。", "性价比不高。"]) is None


# ---------------------------------------------------------------------------
# 转折定位


def test_find_last_adversative_basic():
    text = "位置不错，但是服务差。房间也旧。"
    start, end, marker = find_last_adversative(text)
    assert (start, end, marker) == (5, 7, "但是")
    assert adversative_tail(text) == text[start:]


def test_find_last_adversative_takes_rightmost():
    start, _, marker = find_last_adversative("A但是B不过C")
    assert (start, marker) == (4, "不过")


def test_find_last_adversative_dedupes_short_marker_inside_long():
    # "但是" 内部的 "但" 被长 span 覆盖去重
    _, _, marker = find_last_adversative("但是服务差")
    assert marker == "但是"


def test_find_last_adversative_keke():
    _, _, marker = find_last_adversative("好可是坏")
    assert marker == "可是"


def test_find_last_adversative_none_and_marker_at_end():
    assert find_last_adversative("很好") is None
    assert adversative_tail("很好但") == "但"


def test_adversative_tail_prefix_complement():
    for text in (REVIEW_A, "不错。很好！但是差；可惜。"):
        tail = adversative_tail(text)
        prefix = drop_substring(text, tail)
        assert prefix + tail == text


def test_drop_substring_rejects_non_substring():
    with pytest.raises(ValueError, match="子串不在原文中"):
        drop_substring("abc", "x")


# ---------------------------------------------------------------------------
# 变体构造


def test_build_mechanism_case_all_variants():
    case = make_case_a()
    assert case.positive_clause == "房间干净，"
    assert case.drop_positive == "位置也很好，但是服务太差，性价比不高。"
    assert case.keep_positive_only == "房间干净，"
    assert case.adversative_tail == "但是服务太差，性价比不高。"
    assert case.drop_adversative_tail == "房间干净，位置也很好，"
    assert case.keep_adversative_tail_only == "但是服务太差，性价比不高。"


def test_build_mechanism_case_na_when_no_positive_cue_and_no_adversative():
    case = make_case_b()
    assert case.positive_clause is None
    assert case.drop_positive is None
    assert case.keep_positive_only is None
    assert case.adversative_tail is None
    assert case.drop_adversative_tail is None
    assert case.keep_adversative_tail_only is None


def test_build_mechanism_case_split_only_positive_no_adversative():
    case = build_mechanism_case(0, "t", "房间干净整洁，位置好。", 0, 0.8, 1)
    assert case.drop_positive == "位置好。"
    assert case.keep_positive_only == "房间干净整洁，"
    assert case.drop_adversative_tail is None


# ---------------------------------------------------------------------------
# FP 加载


def write_predictions_csv(tmp_path, rows, name="preds.csv"):
    df = pd.DataFrame(
        rows,
        columns=["id", "review", "label", "prob_positive", "prediction"],
    )
    p = tmp_path / name
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def test_load_false_positive_cases_filters_true_positives(tmp_path):
    rows = [
        ("test-1", REVIEW_A, 0, 0.9, 1),  # FP
        ("test-2", "好评", 1, 0.9, 1),  # TP
        ("test-3", "差", 0, 0.1, 0),  # TN
        ("test-4", "差", 1, 0.1, 0),  # FN
    ]
    p = write_predictions_csv(tmp_path, rows)
    cases = load_false_positive_cases(p)
    assert len(cases) == 1
    assert cases[0].id == "test-1"
    assert cases[0].label == 0
    assert cases[0].recorded_prediction == 1
    assert cases[0].recorded_prob_positive == pytest.approx(0.9)


def test_load_false_positive_cases_preserves_leading_zero_id(tmp_path):
    p = tmp_path / "leading.csv"
    p.write_text(
        "id,review,label,prob_positive,prediction\n007,差,0,0.9,1\n",
        encoding="utf-8",
    )
    cases = load_false_positive_cases(p)
    assert cases[0].id == "007"


def test_load_false_positive_cases_empty_set_rejected(tmp_path):
    rows = [("t", "好评", 1, 0.9, 1)]
    with pytest.raises(ValueError, match="没有假阳性"):
        load_false_positive_cases(write_predictions_csv(tmp_path, rows))


def test_load_false_positive_cases_missing_column_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("id,review,label\nx,差,0\n", "utf-8")
    with pytest.raises(ValueError, match="缺少列"):
        load_false_positive_cases(p)


# ---------------------------------------------------------------------------
# run_mechanism 与汇总


def make_two_case_rows(threshold=0.5):
    case_a = make_case_a()
    case_b = make_case_b()
    prob_by_text = {
        REVIEW_A: 0.9,
        case_a.drop_positive: 0.2,
        case_a.keep_positive_only: 0.8,
        case_a.drop_adversative_tail: 0.3,
        case_a.keep_adversative_tail_only: 0.7,
        REVIEW_B: 0.85,
    }
    rows = run_mechanism(
        [case_a, case_b], make_mock_predict_fn(prob_by_text), threshold
    )
    return case_a, case_b, rows


def test_run_mechanism_row_order_and_original_rows():
    _case_a, _case_b, rows = make_two_case_rows()
    assert [(r["case_id"], r["variant"]) for r in rows] == [
        ("test-1", VARIANT_ORIGINAL),
        ("test-1", VARIANT_DROP_POSITIVE),
        ("test-1", VARIANT_KEEP_POSITIVE_ONLY),
        ("test-1", VARIANT_DROP_ADVERSATIVE_TAIL),
        ("test-1", VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY),
        ("test-2", VARIANT_ORIGINAL),
    ]


def test_run_mechanism_original_row_and_prob_change():
    _case_a, _case_b, rows = make_two_case_rows()
    by_key = {(r["case_id"], r["variant"]): r for r in rows}
    orig_a = by_key[("test-1", VARIANT_ORIGINAL)]
    assert orig_a["prob_positive"] == pytest.approx(0.9)
    assert orig_a["prediction"] == 1
    assert orig_a["prob_change"] == 0.0
    assert orig_a["prediction_correct"] == 0  # FP：原文预测仍为错误正类
    dp = by_key[("test-1", VARIANT_DROP_POSITIVE)]
    assert dp["prediction"] == 0
    assert dp["prediction_correct"] == 1
    assert dp["prob_change"] == pytest.approx(-0.7)
    kpo = by_key[("test-1", VARIANT_KEEP_POSITIVE_ONLY)]
    assert kpo["prediction"] == 1
    assert kpo["prob_change"] == pytest.approx(-0.1)


def test_run_mechanism_na_variants_absent():
    _case_a, _case_b, rows = make_two_case_rows()
    case_b_rows = [r for r in rows if r["case_id"] == "test-2"]
    assert [r["variant"] for r in case_b_rows] == [VARIANT_ORIGINAL]


def test_run_mechanism_threshold_boundary():
    case_a = make_case_a()
    rows = run_mechanism(
        [case_a],
        make_mock_predict_fn(
            {
                REVIEW_A: 0.5,
                case_a.drop_positive: 0.49,
                case_a.keep_positive_only: 0.5,
                case_a.drop_adversative_tail: 0.5,
                case_a.keep_adversative_tail_only: 0.5,
            }
        ),
        threshold=0.5,
    )
    assert [r["prediction"] for r in rows] == [1, 0, 1, 1, 1]  # >=threshold 判正


def test_run_mechanism_length_mismatch_rejected():
    case_a = make_case_a()

    def bad_fn(texts):
        return np.array([0.5])

    with pytest.raises(ValueError, match="期望"):
        run_mechanism([case_a], bad_fn, 0.5)


def test_aggregate_variant_rates_excluding_na():
    _case_a, _case_b, rows = make_two_case_rows()
    stats = aggregate_variant(rows, n_cases=2, variant=VARIANT_DROP_POSITIVE)
    assert stats["n_applicable"] == 1
    assert stats["n_na"] == 1  # test-2 无正向分句，不计入分母
    assert stats["n_flipped_to_correct"] == 1
    assert stats["flip_to_negative_rate"] == pytest.approx(1.0)
    assert stats["still_positive_rate"] == pytest.approx(0.0)
    assert stats["mean_prob_change"] == pytest.approx(-0.7)
    assert stats["flip_case_ids"] == ["test-1"]


def test_aggregate_variant_keep_positive_still_positive_rate():
    _case_a, _case_b, rows = make_two_case_rows()
    stats = aggregate_variant(rows, 2, VARIANT_KEEP_POSITIVE_ONLY)
    assert stats["n_still_positive"] == 1
    assert stats["still_positive_rate"] == pytest.approx(1.0)
    assert stats["flip_to_negative_rate"] == pytest.approx(0.0)


def test_aggregate_variant_tail_variants():
    _case_a, _case_b, rows = make_two_case_rows()
    drop = aggregate_variant(rows, 2, VARIANT_DROP_ADVERSATIVE_TAIL)
    keep = aggregate_variant(rows, 2, VARIANT_KEEP_ADVERSATIVE_TAIL_ONLY)
    assert drop["flip_to_negative_rate"] == pytest.approx(1.0)
    assert drop["flip_case_ids"] == ["test-1"]
    assert keep["flip_to_negative_rate"] == pytest.approx(0.0)
    assert keep["n_applicable"] == 1
    assert keep["n_na"] == 1


def test_aggregate_variant_empty_rows_all_na():
    stats = aggregate_variant([], n_cases=3, variant=VARIANT_DROP_POSITIVE)
    assert stats["n_applicable"] == 0
    assert stats["n_na"] == 3
    assert stats["flip_to_negative_rate"] is None
    assert stats["mean_prob_change"] is None


def test_build_key_metrics_values_and_na_safety():
    _case_a, _case_b, rows = make_two_case_rows()
    stats = {
        variant: aggregate_variant(rows, 2, variant) for variant in OCCLUSION_VARIANTS
    }
    metrics = {m["key"]: m for m in build_key_metrics(stats)}
    assert metrics["drop_positive_flip_to_negative_rate"]["value"] == pytest.approx(1.0)
    assert metrics["keep_positive_only_still_positive_rate"]["value"] == pytest.approx(
        1.0
    )
    assert metrics["drop_adversative_tail_flip_to_negative_rate"][
        "value"
    ] == pytest.approx(1.0)
    assert metrics["keep_adversative_tail_only_flip_to_negative_rate"][
        "value"
    ] == pytest.approx(0.0)
    assert metrics["drop_positive_flip_to_negative_rate"]["display"] == "删肯定句翻负率"
    assert (
        metrics["keep_positive_only_still_positive_rate"]["display"]
        == "仅留肯定句仍正率"
    )
    # 全 N/A 时 value=None 不崩溃
    empty = {v: aggregate_variant([], 2, v) for v in OCCLUSION_VARIANTS}
    assert all(m["value"] is None for m in build_key_metrics(empty))


# ---------------------------------------------------------------------------
# 复现复核 / dumbbell / 案例选择


def test_verify_original_reproduction_match():
    _case_a, _case_b, rows = make_two_case_rows()
    cases = [make_case_a(), make_case_b()]
    recheck = verify_original_reproduction(rows, cases)
    assert recheck["n_cases"] == 2
    assert recheck["n_prediction_match"] == 2
    assert recheck["mismatch_case_ids"] == []
    assert recheck["max_abs_prob_diff"] == pytest.approx(0.0)
    assert recheck["within_tolerance"] is True


def test_verify_original_reproduction_flags_prob_drift_and_mismatch():
    case_a = make_case_a(recorded_prob=0.9)
    case_b = make_case_b(recorded_prob=0.5)  # prob 漂移超出容差
    case_bad = build_mechanism_case(2, "test-3", "差", 0, 0.9, 0)  # 预测不一致
    prob_by_text = {
        REVIEW_A: 0.9,
        case_a.drop_positive: 0.2,
        case_a.keep_positive_only: 0.8,
        case_a.drop_adversative_tail: 0.3,
        case_a.keep_adversative_tail_only: 0.7,
        REVIEW_B: 0.85,
        "差": 0.9,
    }
    rows = run_mechanism(
        [case_a, case_b, case_bad], make_mock_predict_fn(prob_by_text), 0.5
    )
    recheck = verify_original_reproduction(rows, [case_a, case_b, case_bad])
    assert recheck["n_prediction_match"] == 2
    assert recheck["mismatch_case_ids"] == ["test-3"]
    assert recheck["max_abs_prob_diff"] == pytest.approx(0.35)
    assert recheck["within_tolerance"] is False
    assert recheck["prob_tolerance"] == RECHECK_PROB_TOLERANCE


def test_dumbbell_data_sorted_and_na_as_none():
    _case_a, _case_b, rows = make_two_case_rows()
    data = dumbbell_data(rows, (VARIANT_DROP_POSITIVE, VARIANT_DROP_ADVERSATIVE_TAIL))
    assert [d["case_id"] for d in data] == ["test-1", "test-2"]  # 原文概率降序
    assert data[0]["original"] == pytest.approx(0.9)
    assert data[0]["variants"][VARIANT_DROP_POSITIVE] == pytest.approx(0.2)
    assert data[1]["variants"][VARIANT_DROP_ADVERSATIVE_TAIL] is None


def test_select_flip_examples_only_flipped_and_capped():
    _case_a, _case_b, rows = make_two_case_rows()
    examples = select_flip_examples(rows, k=4)
    assert [e["case_id"] for e in examples[VARIANT_DROP_POSITIVE]] == ["test-1"]
    assert [e["case_id"] for e in examples[VARIANT_DROP_ADVERSATIVE_TAIL]] == ["test-1"]
    assert examples[VARIANT_DROP_POSITIVE][0]["focus_text"] == "房间干净，"


# ---------------------------------------------------------------------------
# summary / 产物


def make_summary(rows):
    cases = [make_case_a(), make_case_b()]
    args = argparse.Namespace(predictions="p.csv", run_dir="r")
    infer_meta = {
        "model_snapshot": "snap",
        "revision": "rev",
        "inference_option_order": "average_current_reversed",
        "decision_threshold": 0.5,
    }
    recheck = verify_original_reproduction(rows, cases)
    return build_summary(args, cases, rows, recheck, infer_meta)


def test_build_summary_fields_and_coverage():
    _case_a, _case_b, rows = make_two_case_rows()
    summary = make_summary(rows)
    assert summary["n_false_positives"] == 2
    cov = summary["coverage"]
    assert cov == {
        "n_cases": 2,
        "n_with_positive_clause": 1,
        "n_with_adversative_tail": 1,
        "n_with_both": 1,
        "n_with_neither": 1,  # test-2 无正向分句且无转折
    }
    assert "不外推" in summary["descriptive_note"]
    # variant_stats 只覆盖四个 occlusion 变体（original 由 original_recheck 覆盖）
    assert VARIANT_ORIGINAL not in summary["variant_stats"]


def test_build_cases_payload_na_variants_are_none():
    _case_a, _case_b, rows = make_two_case_rows()
    payload = build_cases_payload([make_case_a(), make_case_b()], rows)
    assert payload["cases"][0]["positive_clause_cue_hits"] == 1  # 干净
    assert payload["cases"][0]["adversative_tail_negative_cue_hits"] >= 1  # 太差
    case_b = payload["cases"][1]
    assert case_b["variants"][VARIANT_DROP_POSITIVE] is None
    assert case_b["variants"][VARIANT_DROP_ADVERSATIVE_TAIL] is None
    assert case_b["variants"][VARIANT_ORIGINAL]["prob_positive"] == pytest.approx(0.85)


def test_build_readme_contains_rates_and_scope_note():
    _case_a, _case_b, rows = make_two_case_rows()
    summary = make_summary(rows)
    examples = select_flip_examples(rows)
    readme = build_readme(summary, examples)
    assert "删肯定句翻负率" in readme
    assert "仅留肯定句仍正率" in readme
    assert "删转折末段翻负率" in readme
    assert "仅留末段翻负率" in readme
    assert "100.0%" in readme  # mock 下三个翻负率均为 1.0
    assert "不外推" in readme
    assert "test-1" in readme  # 真实翻转案例
    assert "复现复核" in readme


def test_write_outputs_writes_all_artifacts(tmp_path):
    _case_a, _case_b, rows = make_two_case_rows()
    summary = make_summary(rows)
    examples = select_flip_examples(rows)
    payload = build_cases_payload([make_case_a(), make_case_b()], rows)
    paths = write_outputs(summary, rows, payload, examples, tmp_path)
    assert paths["summary"].exists() and paths["cases_json"].exists()
    assert paths["cases_csv"].exists() and paths["figure"].exists()
    assert paths["readme"].exists()
    # CSV 行数与列
    df = pd.read_csv(paths["cases_csv"], encoding="utf-8-sig")
    assert len(df) == len(rows)
    assert list(df.columns)[:3] == ["case_index", "case_id", "variant"]
    # JSON 可解析且结构完整
    loaded = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert len(loaded["key_metrics"]) == 4
    cases_json = json.loads(paths["cases_json"].read_text(encoding="utf-8"))
    assert len(cases_json["cases"]) == 2
    assert paths["figure"].stat().st_size > 1000


# ---------------------------------------------------------------------------
# CLI 防呆：只读入口，无推理开关


def test_arg_parser_has_no_threshold_or_precision_knobs():
    parser = build_arg_parser()
    args = parser.parse_args([])
    namespace = vars(args)
    assert "threshold" not in namespace
    assert "tf32" not in namespace
    assert "precision" not in namespace
    assert args.online is False  # 默认完全离线
    assert args.device is None  # 默认自动设备
