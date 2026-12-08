"""data 模块单元测试：划分比例、确定性、无泄漏、空评论保留。"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.data import (
    _build_audit,
    load_raw,
    prepare_splits,
    write_splits,
)


def _toy_df(n_per_label: int = 50) -> pd.DataFrame:
    rows = []
    for i in range(n_per_label):
        rows.append({"review": f"好评_{i}", "label": 1})
        rows.append({"review": f"差评_{i}", "label": 0})
    rows.append({"review": "", "label": 1})  # 空评论应被保留
    rows.append({"review": "重复文本", "label": 0})
    rows.append({"review": "重复文本", "label": 0})  # 完全重复文本不跨划分
    return pd.DataFrame(rows)


def test_split_sizes_and_stratification():
    df = _toy_df()
    result = prepare_splits(df, seed=42, ratios=(0.8, 0.1, 0.1))
    total = sum(len(d) for d in result.splits.values())
    assert total == len(df), "划分后总行数必须保持不变"
    for name in ("train", "validation", "test"):
        split = result.splits[name]
        assert list(split.columns) == ["id", "review", "label"]
        # 分层：各划分内正负比例与整体接近
        pos_ratio = (split["label"] == 1).mean()
        assert 0.3 < pos_ratio < 0.8
    train_frac = len(result.splits["train"]) / total
    assert abs(train_frac - 0.8) < 0.05


def test_split_deterministic_same_seed():
    df = _toy_df()
    a = prepare_splits(df, seed=42)
    b = prepare_splits(df, seed=42)
    for name in ("train", "validation", "test"):
        pd.testing.assert_frame_equal(a.splits[name], b.splits[name])


def test_split_differs_across_seeds():
    df = _toy_df()
    a = prepare_splits(df, seed=42)
    b = prepare_splits(df, seed=43)
    # id 相同但文本归属不同即可认为划分变化
    assert not a.splits["train"]["review"].equals(b.splits["train"]["review"])


def test_no_id_or_text_leakage():
    df = _toy_df()
    result = prepare_splits(df, seed=42)
    all_ids = pd.concat([d["id"] for d in result.splits.values()])
    assert all_ids.is_unique
    text_sets = {n: set(d["review"]) for n, d in result.splits.items()}
    for a, set_a in text_sets.items():
        for b, set_b in text_sets.items():
            if a != b:
                assert not (set_a & set_b), f"{a}/{b} 存在重复文本"
    checks = result.audit["checks"]
    assert checks["ids_unique_across_splits"]
    assert checks["no_exact_text_overlap_across_splits"]


def test_empty_review_preserved():
    df = _toy_df()
    result = prepare_splits(df, seed=42)
    empties = sum((d["review"] == "").sum() for d in result.splits.values())
    assert empties == 1


def test_duplicate_text_stays_in_one_split():
    df = _toy_df()
    result = prepare_splits(df, seed=42)
    homes = [
        name for name, d in result.splits.items() if (d["review"] == "重复文本").any()
    ]
    assert len(homes) == 1
    assert (result.splits[homes[0]]["review"] == "重复文本").sum() == 2


def test_load_raw_and_write_splits(tmp_path=None):
    import csv
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "raw.csv"
        with src.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["label", "review"])
            w.writerow([1, "很好"])
            w.writerow([0, ""])  # 空评论字段
            w.writerow([1, '含,逗号和"引号"'])
            for i in range(20):
                w.writerow([i % 2, f"样例评论{i}"])
        df = load_raw(src)
        assert len(df) == 23
        assert (df["review"] == "").sum() == 1

        result = prepare_splits(df, seed=42)
        out = tmp / "out"
        written = write_splits(result, out, source_path=src)
        for name in ("train", "validation", "test", "audit"):
            assert written[name].exists()
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        assert audit["seed"] == 42
        assert audit["total_rows"] == 23
        reread = pd.read_csv(out / "test.csv", encoding="utf-8")
        assert list(reread.columns) == ["id", "review", "label"]


def test_row_count_preserved_compares_against_source_rows():
    # audit 的 row_count_preserved 必须比较输入行数：输入行数与划分总行数
    # 不一致（模拟行丢失）时必须检查失败并抛错，而不是恒真。
    df = _toy_df()
    result = prepare_splits(df, seed=42)
    assert result.audit["source_rows"] == len(df)
    assert result.audit["checks"]["row_count_preserved"] is True

    lost = {name: d.iloc[:-1] for name, d in result.splits.items()}  # 每个划分丢一行
    try:
        _build_audit(lost, seed=42, ratios=(0.8, 0.1, 0.1), source_rows=len(df))
    except AssertionError:
        pass
    else:
        raise AssertionError("行丢失时 _build_audit 应抛 AssertionError")


def test_write_splits_records_source_sha256():
    import hashlib
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "raw.csv"
        src.write_text("label,review\n1,好\n0,差\n", encoding="utf-8")
        df = load_raw(src)
        result = prepare_splits(df, seed=42)
        write_splits(result, tmp / "out", source_path=src)
        audit = json.loads((tmp / "out" / "audit.json").read_text(encoding="utf-8"))
        expected = hashlib.sha256(src.read_bytes()).hexdigest()
        assert audit["source_sha256"] == expected
        assert audit["source"] == str(src)


def test_invalid_inputs_raise():
    df = _toy_df()
    try:
        prepare_splits(df, seed=42, ratios=(0.5, 0.3, 0.3))
    except ValueError:
        pass
    else:
        raise AssertionError("比例和不为 1 应抛 ValueError")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.csv"
        bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
        try:
            load_raw(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("缺字段应抛 ValueError")
