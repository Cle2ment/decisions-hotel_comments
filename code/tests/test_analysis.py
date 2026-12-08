"""analysis 分片规则、输入校验与指标汇总测试。"""

from __future__ import annotations

import csv
import json

import pytest

from hotel_sentiment.analysis import (
    FAILURE_COLUMNS,
    REQUIRED_COLUMNS,
    assign_slice,
    collect_failure_cases,
    load_predictions_csv,
    mark_contrast,
    mark_negation,
    summarize_all_slices,
    summarize_slice,
    write_outputs,
)
from hotel_sentiment.metrics import compute_metrics

# --- 规则标记：真实中文例句 --------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "房间太差，不会有下次了",
        "服务员根本没有回应我的要求",
        "未提供发票，也没有道歉",
        "别订这家，千万别来",
        "空调不好，噪音大",  # 不好
        "退房后没有打扫房间",  # 没有
        "报修后一直未解决问题",  # 未
        "劝你别入住这家酒店",  # 别
        "性价比低，不推荐",  # 不推荐
        "房间无望改善",  # 无：表外，仍按候选命中（见 docstring 限制）
    ],
)
def test_mark_negation_real_examples(text):
    assert mark_negation(text)


@pytest.mark.parametrize(
    "text",
    [
        "房间很干净，设施齐全",
        "前台热情，早餐丰富，性价比高",
        "位置便利，出行方便",
        # 惯用语误报回归：遮蔽表内的非否定用法不得触发 negation
        "服务不错",
        "位置不错，但是服务差",
        "房间特别干净",
        "别人推荐来的，果然可以",
        "下次未来再来住",
        "早餐不错，不过品种可以再丰富",  # 不错/不过均遮蔽
        "无奈行程有变，提前退房了",  # 无奈
        "无论什么时候入住都很快",  # 无论
        "酒店附近有别墅区",  # 别墅
        "他不断帮忙提行李",  # 不断
        "住了不久就离开了",  # 不久
        "不但干净，而且安静",  # 不但
        "这里不只便宜，位置也好",  # 不只
    ],
)
def test_mark_negation_clean_examples(text):
    assert not mark_negation(text)


@pytest.mark.parametrize(
    "text",
    [
        "酒店位置不错，但隔音很差",
        "早餐种类多，但是味道一般",
        "价格不便宜，然而设施陈旧",
        "房间挺大，不过空调不制冷",
        "宣传得很好，实际却很失望",
    ],
)
def test_mark_contrast_real_examples(text):
    assert mark_contrast(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("房间不好，但是位置还行", "both"),  # 真否定 + 转折
        ("没有热水", "negation"),
        ("但是位置偏远", "contrast"),
        ("位置不错，但是服务差", "contrast"),  # 不错被遮蔽后不触发否定
        ("房间干净，服务周到", "plain"),
        ("服务不错", "plain"),  # 惯用语误报回归
    ],
)
def test_assign_slice(text, expected):
    assert assign_slice(text) == expected


def test_mask_negation_exclusions():
    from hotel_sentiment.analysis import mask_negation_exclusions

    masked = mask_negation_exclusions("服务不错，但是性价比不高")
    assert "不错" not in masked
    assert "不高" in masked  # 真实否定保留
    assert len(masked) == len("服务不错，但是性价比不高")  # 等长替换


# --- 输入校验 ----------------------------------------------------------------------

FIELDS = list(REQUIRED_COLUMNS)


def _row(rid, review, label, p, pred=None, conf=None, correct=None):
    pred = int(p >= 0.5) if pred is None else pred
    conf = max(p, 1 - p) if conf is None else conf
    correct = int(pred == label) if correct is None else correct
    return {
        "id": rid,
        "review": review,
        "label": label,
        "prob_positive": p,
        "prediction": pred,
        "confidence": conf,
        "correct": correct,
    }


def _write_csv(path, rows, fieldnames=FIELDS):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictions_csv(tmp_path / "nope.csv")


def test_load_missing_column(tmp_path):
    p = tmp_path / "bad.csv"
    _write_csv(p, [_row("a", "房间不错", 1, 0.9)], fieldnames=FIELDS[:-1])
    with pytest.raises(ValueError, match="缺少必需列"):
        load_predictions_csv(p)


def test_load_rejects_bad_label_and_prob(tmp_path):
    p = tmp_path / "bad_label.csv"
    _write_csv(p, [_row("a", "x", 2, 0.9)])
    with pytest.raises(ValueError, match="label"):
        load_predictions_csv(p)

    p2 = tmp_path / "bad_prob.csv"
    _write_csv(p2, [_row("a", "x", 1, 1.5)])
    with pytest.raises(ValueError, match="prob_positive"):
        load_predictions_csv(p2)


def test_load_rejects_empty(tmp_path):
    p = tmp_path / "empty.csv"
    _write_csv(p, [])
    with pytest.raises(ValueError, match="无数据行"):
        load_predictions_csv(p)


# --- 指标汇总：与 compute_metrics 同口径 -------------------------------------------


def _mixed_rows():
    return [
        _row("n1", "房间没有热水，太差了", 0, 0.1),  # negation, 正确
        _row("n2", "不会再来，服务不好", 0, 0.8),  # negation, FP 高置信错误
        _row("c1", "位置好，但是隔音差", 0, 0.7),  # contrast, FP
        _row("c2", "早餐丰富，但是价格偏高", 1, 0.9),  # contrast, 正确
        _row("b1", "没有电梯，但前台热情", 1, 0.4),  # both, FN
        _row("p1", "干净整洁，值得推荐", 1, 0.95),  # plain, 正确
        _row("p2", "设施齐全", 1, 0.3),  # plain, FN
        _row("p3", "环境安静", 0, 0.2),  # plain, 正确
    ]


def test_summarize_all_slices_counts_and_metrics():
    rows = load_predictions_from_rows(_mixed_rows())
    reports = summarize_all_slices(rows)

    assert reports["overall"].n == 8
    assert reports["negation"].n == 2
    assert reports["contrast"].n == 2
    assert reports["both"].n == 1
    assert reports["plain"].n == 3

    # 小样本分片必须标注不足
    for name in ("negation", "contrast", "both", "plain"):
        assert not reports[name].sufficient_sample
        assert reports[name].notes

    # overall 与 compute_metrics 完全同口径
    y = [r.label for r in rows]
    p = [r.prob_positive for r in rows]
    m = compute_metrics(y, p)
    ov = reports["overall"]
    assert ov.accuracy == pytest.approx(m["accuracy"])
    assert ov.macro_f1 == pytest.approx(m["macro_f1"])
    assert ov.ece == pytest.approx(m["ece"])
    assert ov.negative_recall == pytest.approx(m["negative_recall"])
    assert ov.positive_recall == pytest.approx(m["positive_recall"])
    assert ov.n_errors == sum(1 for r in rows if r.correct == 0)


def load_predictions_from_rows(dict_rows):
    from hotel_sentiment.analysis import PredictionRow

    return [
        PredictionRow(
            id=r["id"],
            review=r["review"],
            label=int(r["label"]),
            prob_positive=float(r["prob_positive"]),
            prediction=int(r["prediction"]),
            confidence=float(r["confidence"]),
            correct=int(r["correct"]),
        )
        for r in dict_rows
    ]


def test_summarize_empty_slice():
    rep = summarize_slice([], "contrast")
    assert rep.n == 0
    assert not rep.sufficient_sample
    assert rep.accuracy is None
    assert rep.n_errors == 0


# --- 失败案例与输出产物 ------------------------------------------------------------


def test_failure_cases_sorted_and_tagged():
    rows = load_predictions_from_rows(_mixed_rows())
    cases = collect_failure_cases(rows)
    assert len(cases) == 4  # n2(FP), c1(FP), b1(FN), p2(FN)
    # 高置信错误优先
    confs = [c["confidence"] for c in cases]
    assert confs == sorted(confs, reverse=True)
    assert cases[0]["id"] == "n2"  # FP conf 0.8
    for c in cases:
        assert c["reason_tag"] == "rule_candidate"
        assert c["review_status"] == "needs_review"
        assert c["error_type"] in ("false_positive", "false_negative")
    # 保留原文与真实/预测/概率
    assert cases[0]["review"] == "不会再来，服务不好"
    assert cases[0]["label"] == 0
    assert cases[0]["prediction"] == 1
    assert cases[0]["prob_positive"] == pytest.approx(0.8)


def test_write_outputs_files(tmp_path):
    rows = load_predictions_from_rows(_mixed_rows())
    reports = write_outputs(rows, tmp_path)

    metrics = json.loads((tmp_path / "slice_metrics.json").read_text(encoding="utf-8"))
    assert metrics["source_n"] == 8
    assert set(metrics["slices"]) == {
        "overall",
        "negation",
        "contrast",
        "both",
        "plain",
    }
    assert (
        "规则候选" in metrics["rule_disclaimer"] or "规则" in metrics["rule_disclaimer"]
    )
    assert metrics["slices"]["negation"]["n"] == 2

    with (tmp_path / "slice_predictions.csv").open(encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    assert len(pred_rows) == 8
    assert pred_rows[0]["slice"] == "negation"

    with (tmp_path / "failure_cases.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        assert tuple(reader.fieldnames) == FAILURE_COLUMNS
        fail_rows = list(reader)
    assert len(fail_rows) == 4
    assert all(r["review_status"] == "needs_review" for r in fail_rows)

    # 返回报告与 JSON 一致
    assert reports["plain"].n == metrics["slices"]["plain"]["n"]
