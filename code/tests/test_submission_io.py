"""提交格式 I/O 的合规校验与答案评分测试（不加载模型）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hotel_sentiment import submission_io
from hotel_sentiment.metrics import compute_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def make_submission(tmp_path, rows, meta=None, name="out.csv"):
    """写一份提交 CSV 与 meta.json；rows 为 (id, pred_label, confidence, latency_ms)。"""
    df = pd.DataFrame(rows, columns=submission_io.SUBMISSION_COLUMNS)
    out = tmp_path / name
    df.to_csv(out, index=False, encoding="utf-8-sig")
    if meta is not None:
        submission_io.write_meta(meta, out)
    return out


def make_input(tmp_path, ids, name="in.csv"):
    df = pd.DataFrame({"id": ids, "review": ["评论"] * len(ids)})
    p = tmp_path / name
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def valid_meta(n=2, **overrides):
    meta = submission_io.build_meta(
        topic=1,
        num_samples=n,
        batch_size=1,
        device="cuda",
        model_load_sec=3.0,
        inference_sec=0.032,
    )
    meta.update(overrides)
    return meta


# ---------- 读写 ----------


def test_read_test_input_utf8_sig(tmp_path):
    p = tmp_path / "bom.csv"
    p.write_bytes("id,review\nA1,房间不错\n".encode("utf-8-sig"))
    df = submission_io.read_test_input(p)
    assert df.columns.tolist() == ["id", "review"]
    assert df["id"].tolist() == ["A1"]


def test_write_then_read_roundtrip_and_meta_path(tmp_path):
    rows = [("A1", 1, 0.9, 15.0), ("A2", 0, 0.8, 16.0)]
    out = make_submission(tmp_path, rows, meta=valid_meta())
    df = submission_io.read_submission(out)
    assert df.columns.tolist() == submission_io.SUBMISSION_COLUMNS
    assert df["pred_label"].tolist() == [1, 0]
    assert submission_io.meta_path_for(out).name == "out.csv.meta.json"
    assert submission_io.meta_path_for(out).exists()


def test_write_meta_rejects_extra_and_missing_keys(tmp_path):
    with pytest.raises(ValueError, match="固定键之外"):
        submission_io.write_meta({**valid_meta(), "extra": 1}, tmp_path / "o.csv")
    bad = valid_meta()
    del bad["device"]
    with pytest.raises(ValueError, match="缺少键"):
        submission_io.write_meta(bad, tmp_path / "o.csv")


def test_build_meta_avg_consistent():
    meta = submission_io.build_meta(1, 10, 1, "cuda", 3.12, 0.1653)
    assert meta["avg_inference_ms"] == pytest.approx(16.53, abs=0.01)
    assert submission_io.validate_meta(meta, num_rows=10) == []


# ---------- 格式校验 ----------


def test_validate_sample_output_passes():
    """data/sample_output.csv + meta 必须通过格式检查。"""
    report = submission_io.validate_submission(
        DATA_DIR / "sample_input.csv", DATA_DIR / "sample_output.csv"
    )
    assert report["ok"], report["errors"]
    assert report["rows"] == 10


def test_validate_ok_minimal(tmp_path):
    inp = make_input(tmp_path, ["a", "b"])
    out = make_submission(
        tmp_path, [("a", 1, 0.9, 1.0), ("b", 0, 0.7, 2.0)], valid_meta()
    )
    assert submission_io.validate_submission(inp, out)["ok"]


def test_validate_rejects_wrong_columns(tmp_path):
    inp = make_input(tmp_path, ["a"])
    df = pd.DataFrame({"id": ["a"], "prediction": [1], "confidence": [0.9]})
    out = tmp_path / "old3.csv"
    df.to_csv(out, index=False)
    report = submission_io.validate_submission(inp, out)
    assert not report["ok"]
    assert any("输出列必须为" in e for e in report["errors"])


def test_validate_rejects_row_count_and_id_order(tmp_path):
    inp = make_input(tmp_path, ["a", "b"])
    out = make_submission(
        tmp_path, [("b", 1, 0.9, 1.0), ("a", 0, 0.7, 2.0)], valid_meta()
    )
    report = submission_io.validate_submission(inp, out)
    assert not report["ok"]
    assert any("id 顺序" in e for e in report["errors"])

    out2 = make_submission(
        tmp_path, [("a", 1, 0.9, 1.0)], valid_meta(n=1), name="one.csv"
    )
    report2 = submission_io.validate_submission(inp, out2)
    assert not report2["ok"]
    assert any("行数" in e for e in report2["errors"])


@pytest.mark.parametrize(
    "row,match",
    [
        (("a", 2, 0.9, 1.0), "pred_label"),
        (("a", 0.5, 0.9, 1.0), "pred_label"),  # 不得被截断为 0 误判合法
        (("a", 1.2, 0.9, 1.0), "pred_label"),
        (("a", 1, 1.2, 1.0), "confidence"),
        (("a", 1, 0.9, -0.5), "latency_ms"),
    ],
)
def test_validate_rejects_bad_values(tmp_path, row, match):
    inp = make_input(tmp_path, ["a"])
    out = make_submission(tmp_path, [row], valid_meta(n=1))
    report = submission_io.validate_submission(inp, out)
    assert not report["ok"]
    assert any(match in e for e in report["errors"])


def test_validate_rejects_missing_or_inconsistent_meta(tmp_path):
    inp = make_input(tmp_path, ["a"])
    out = make_submission(tmp_path, [("a", 1, 0.9, 1.0)])  # 无 meta
    report = submission_io.validate_submission(inp, out)
    assert not report["ok"]
    assert any("缺少 meta" in e for e in report["errors"])

    out2 = make_submission(
        tmp_path, [("a", 1, 0.9, 1.0)], valid_meta(num_samples=5), name="m2.csv"
    )
    report2 = submission_io.validate_submission(inp, out2)
    assert not report2["ok"]
    assert any("num_samples" in e for e in report2["errors"])

    out3 = make_submission(
        tmp_path,
        [("a", 1, 0.9, 1.0)],
        valid_meta(n=1, avg_inference_ms=999.0),
        name="m3.csv",
    )
    report3 = submission_io.validate_submission(inp, out3)
    assert not report3["ok"]
    assert any("avg_inference_ms" in e for e in report3["errors"])

    out4 = make_submission(
        tmp_path, [("a", 1, 0.9, 1.0)], valid_meta(n=1, batch_size=4), name="m4.csv"
    )
    report4 = submission_io.validate_submission(inp, out4)
    assert not report4["ok"]
    assert any("batch_size" in e for e in report4["errors"])


# ---------- 评分 ----------


def test_prob_positive_from_pred_conf():
    p = submission_io.prob_positive_from_pred_conf([1, 0], [0.9, 0.8])
    assert p.tolist() == pytest.approx([0.9, 0.2])
    with pytest.raises(ValueError, match="0/1"):
        submission_io.prob_positive_from_pred_conf([2], [0.9])


def test_prob_positive_tie_keeps_pred_label_and_confidence():
    """pred=0/conf=0.5 平局：还原 p 严格 <0.5 判 0，置信度恰为 0.5 不变。"""
    from hotel_sentiment.metrics import predict_labels

    p = submission_io.prob_positive_from_pred_conf([0], [0.5])
    assert p[0] < 0.5
    assert int(predict_labels(p)[0]) == 0  # 与提交 pred_label 一致
    assert max(p[0], 1.0 - p[0]) == 0.5  # ECE 置信度不变

    # pred=1/conf=0.5 仍按阈值判 1
    p1 = submission_io.prob_positive_from_pred_conf([1], [0.5])
    assert p1[0] == 0.5
    assert int(predict_labels(p1)[0]) == 1

    # 不自洽提交（pred=1/conf=0.4、pred=0/conf=0.4）也保持预测与 pred_label 一致
    p_mix = submission_io.prob_positive_from_pred_conf([1, 0], [0.4, 0.4])
    assert predict_labels(p_mix).tolist() == [1, 0]


def test_score_submission_tie_prediction_matches_pred_label(tmp_path):
    """pred=0/conf=0.5 的行评分时按 0 计：答案为 0 应得满分。"""
    ans = pd.DataFrame({"id": ["a", "b"], "label": [0, 1]})
    ans_path = tmp_path / "ans.csv"
    ans.to_csv(ans_path, index=False, encoding="utf-8-sig")
    sub = make_submission(tmp_path, [("a", 0, 0.5, 1.0), ("b", 1, 0.5, 1.0)])
    result = submission_io.score_submission(ans_path, sub)
    assert result["accuracy"] == 1.0
    assert result["negative_recall"] == 1.0
    assert result["positive_recall"] == 1.0


def test_score_submission_metrics_and_strata(tmp_path):
    ans = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "label": [1, 0, 1, 0],
            "category": ["basic_clear", "basic_clear", "negation", "negation"],
            "difficulty": ["Easy", "Easy", "Medium", "Medium"],
        }
    )
    ans_path = tmp_path / "ans.csv"
    ans.to_csv(ans_path, index=False, encoding="utf-8-sig")
    # 预测：a 对、b 错、c 对、d 对 → acc=0.75；basic_clear 1/2，negation 2/2
    sub = make_submission(
        tmp_path,
        [
            ("a", 1, 0.9, 1.0),
            ("b", 1, 0.8, 1.0),
            ("c", 1, 0.7, 1.0),
            ("d", 0, 0.6, 1.0),
        ],
    )
    result = submission_io.score_submission(ans_path, sub)

    prob_pos = np.array([0.9, 0.8, 0.7, 0.4])
    expected = compute_metrics([1, 0, 1, 0], prob_pos, latency_ms=[1.0, 1.0, 1.0, 1.0])
    for key in ("accuracy", "macro_f1", "negative_recall", "positive_recall", "ece"):
        assert result[key] == pytest.approx(expected[key])
    assert result["accuracy"] == pytest.approx(0.75)

    strata = result["stratified_accuracy"]
    assert strata["category"]["basic_clear"] == {"n_samples": 2, "accuracy": 0.5}
    assert strata["category"]["negation"] == {"n_samples": 2, "accuracy": 1.0}
    assert strata["difficulty"]["Easy"]["accuracy"] == 0.5
    assert strata["difficulty"]["Medium"]["accuracy"] == 1.0


def test_score_submission_reorders_by_answer_id(tmp_path):
    ans = pd.DataFrame({"id": ["a", "b"], "label": [1, 0]})
    ans_path = tmp_path / "ans.csv"
    ans.to_csv(ans_path, index=False, encoding="utf-8-sig")
    sub = make_submission(tmp_path, [("b", 0, 0.9, 1.0), ("a", 1, 0.9, 1.0)])
    result = submission_io.score_submission(ans_path, sub)
    assert result["accuracy"] == 1.0


def test_score_submission_id_mismatch_rejected(tmp_path):
    ans = pd.DataFrame({"id": ["a", "b"], "label": [1, 0]})
    ans_path = tmp_path / "ans.csv"
    ans.to_csv(ans_path, index=False, encoding="utf-8-sig")
    sub = make_submission(tmp_path, [("a", 1, 0.9, 1.0), ("x", 0, 0.9, 1.0)])
    with pytest.raises(ValueError, match="id 集合"):
        submission_io.score_submission(ans_path, sub)


def test_score_sample_answer(tmp_path):
    """样例：sample_output 对 sample_answer 评分可运行且指标在合法范围。"""
    result = submission_io.score_submission(
        DATA_DIR / "sample_answer.csv", DATA_DIR / "sample_output.csv"
    )
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert 0.0 <= result["ece"] <= 1.0
    assert set(result["stratified_accuracy"]) == {"category", "difficulty"}


def test_meta_json_written_is_valid_json(tmp_path):
    out = make_submission(tmp_path, [("a", 1, 0.9, 1.0)], valid_meta(n=1))
    with open(submission_io.meta_path_for(out), encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["topic"] == 1 and meta["num_samples"] == 1
