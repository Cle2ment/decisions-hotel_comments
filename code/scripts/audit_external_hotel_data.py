"""外部酒店评论数据可行性审计（只读，不接入训练）。

输入（需先下载到 artifacts/external_audit/）：
- Kaggle 携程数据：kaggle_ctrip/comment.xlsx（sheet ``comment``）
- MAiDE-up：maide_up_all_data.csv（取 Review_Language=Chinese 且 source=0 的真实评论）

输出（全部写入 artifacts/external_audit/，不触碰 data/ 与训练产物）：
- audit_report.json：结构、标签分布、与审核版重叠率、近重复估计
- kaggle_review_sample.csv / maide_review_sample.csv：人工审核抽样
- 不修改任何训练/验证/测试划分；与 test 的重叠只用于“排除”评估，不用于调参。

用法（在 code/ 下执行）::

    uv run --with openpyxl python scripts/audit_external_hotel_data.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts/external_audit"
CHN_PATH = (
    ROOT
    / "vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv"
)
SHINGLE = 20


def normalize(text: object) -> str:
    """空白归一化：用于精确重叠判定，不做分词或语义改写。"""
    s = re.sub(r"\s+", "", str(text if text is not None else ""))
    return s.strip()


def length_stats(texts: pd.Series) -> dict[str, float | int]:
    lengths = texts.fillna("").astype(str).str.len()
    return {
        "rows": int(lengths.size),
        "empty": int((lengths == 0).sum()),
        "mean": round(float(lengths.mean()), 2),
        "p50": float(np.percentile(lengths, 50)),
        "p90": float(np.percentile(lengths, 90)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
    }


def shingle_set(texts: pd.Series, size: int = SHINGLE) -> set[str]:
    out: set[str] = set()
    for raw in texts.fillna("").astype(str):
        t = normalize(raw)
        for i in range(0, max(1, len(t) - size + 1), size):
            out.add(t[i : i + size])
    return out


def overlap_stats(
    external: pd.Series, chn_keys: set[str], chn_shingles: set[str]
) -> dict[str, float | int]:
    keys = external.map(normalize)
    exact = int(keys.isin(chn_keys).sum())
    near = 0
    for raw in external.fillna("").astype(str):
        t = normalize(raw)
        if any(
            t[i : i + SHINGLE] in chn_shingles
            for i in range(0, max(1, len(t) - SHINGLE + 1), SHINGLE)
        ):
            near += 1
    rows = int(keys.size)
    return {
        "rows": rows,
        "exact_match_rows": exact,
        "exact_match_ratio": round(exact / rows, 4) if rows else 0.0,
        "shared_20char_shingle_rows": near,
        "shared_20char_shingle_ratio": round(near / rows, 4) if rows else 0.0,
    }


def audit_kaggle(path: Path, chn_keys: set[str], chn_shingles: set[str]) -> dict:
    frame = pd.read_excel(path, sheet_name="comment")
    review = frame["评论内容"].fillna("").astype(str)
    rating = pd.to_numeric(frame["评分"], errors="coerce")
    result: dict[str, object] = {
        "source": str(path),
        "sheet": "comment",
        "note": (
            "comment.xlsx 的 数据 sheet 是景点（非酒店）信息，hotel.xlsx 是酒店元数据；"
            "真正的酒店评论只有 comment sheet 的非空行"
        ),
        "columns": frame.columns.tolist(),
        "rows": len(frame),
        "nonempty_text_rows": int((review.str.strip() != "").sum()),
        "unique_hotels": int(frame.loc[review.str.strip() != "", "酒店ID"].nunique()),
        "duplicate_comment_ids": int(frame["评论ID"].duplicated().sum()),
        "duplicate_texts": int(review.map(normalize).duplicated().sum()),
        "text_length": length_stats(review),
        "rating_missing": int(rating.isna().sum()),
        "rating_distribution": {
            str(k): int(v) for k, v in rating.value_counts().sort_index().items()
        },
    }
    # 标签映射：4–5 星→正、0.5–2 星→负，其余（2.5–3.5）剔除，避免中性弱标签。
    mapped = pd.Series(np.where(rating >= 4, 1, np.where(rating <= 2, 0, -1)))
    keep = (mapped >= 0) & (review.str.strip() != "")
    usable = frame.loc[keep].copy()
    usable["label"] = mapped[keep].astype(int)
    usable["review"] = review[keep]
    result["label_mapping"] = "评分>=4 -> 1；评分<=2 -> 0；其余剔除"
    result["usable_rows"] = len(usable)
    result["usable_positive"] = int((usable["label"] == 1).sum())
    result["usable_negative"] = int((usable["label"] == 0).sum())
    result["dropped_neutral_or_empty"] = int(len(frame) - len(usable))
    result["overlap_with_chnsenticorp"] = overlap_stats(
        usable["review"], chn_keys, chn_shingles
    )
    return {"report": result, "usable": usable}


def audit_maide(path: Path, chn_keys: set[str], chn_shingles: set[str]) -> dict:
    frame = pd.read_csv(path)
    real_cn = frame[
        (frame["Review_Language"] == "Chinese") & (frame["source"] == 0)
    ].copy()
    upside = real_cn["Upside_Review"].fillna("").astype(str)
    downside = real_cn["Downside_Review"].fillna("").astype(str)
    combined = (upside + " " + downside).str.strip()
    real_cn["review"] = combined
    score = pd.to_numeric(real_cn["Review_Score"], errors="coerce")
    result: dict[str, object] = {
        "source": str(path),
        "columns": frame.columns.tolist(),
        "rows_total": len(frame),
        "rows_chinese_real": len(real_cn),
        "rows_chinese_generated_excluded": int(
            ((frame["Review_Language"] == "Chinese") & (frame["source"] == 1)).sum()
        ),
        "sentiment_distribution": {
            str(k): int(v) for k, v in real_cn["Sentiment"].value_counts().items()
        },
        "score_distribution": {
            str(k): int(v) for k, v in score.value_counts().sort_index().items()
        },
        "sentiment_score_crosstab": pd.crosstab(
            real_cn["Sentiment"], pd.cut(score, [0, 4, 7, 10], include_lowest=True)
        )
        .rename(columns=str)
        .to_dict(),
        "text_length": length_stats(combined),
        "only_upside": int(((upside != "") & (downside == "")).sum()),
        "only_downside": int(((upside == "") & (downside != "")).sum()),
        "both_sides": int(((upside != "") & (downside != "")).sum()),
        "empty_review": int((combined == "").sum()),
    }
    nonempty = real_cn[real_cn["review"] != ""]
    result["overlap_with_chnsenticorp"] = overlap_stats(
        nonempty["review"], chn_keys, chn_shingles
    )
    return {"report": result, "usable": nonempty}


def stratified_sample(
    frame: pd.DataFrame, label_col: str, n_per_cell: int, seed: int = 42
) -> pd.DataFrame:
    work = frame.copy()
    lengths = work["review"].str.len()
    work["_len_bucket"] = pd.qcut(
        lengths.rank(method="first"), 3, labels=["short", "mid", "long"]
    )
    parts = []
    for (_, _), group in work.groupby([label_col, "_len_bucket"], observed=True):
        parts.append(group.sample(min(n_per_cell, len(group)), random_state=seed))
    return pd.concat(parts).drop(columns=["_len_bucket"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--kaggle", default=None)
    parser.add_argument("--maide", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if "external_audit" not in out_dir.parts:
        raise SystemExit("输出目录必须位于 artifacts/external_audit/，避免污染训练产物")
    out_dir.mkdir(parents=True, exist_ok=True)
    kaggle_path = (
        Path(args.kaggle) if args.kaggle else out_dir / "kaggle_ctrip/comment.xlsx"
    )
    maide_path = Path(args.maide) if args.maide else out_dir / "maide_up_all_data.csv"

    chn = pd.read_csv(CHN_PATH)
    chn_keys = set(chn["review"].map(normalize))
    chn_shingles = shingle_set(chn["review"])
    split_overlap = {}
    for split in ("train", "validation", "test"):
        part = pd.read_csv(ROOT / f"artifacts/data/{split}.csv")
        split_overlap[split] = {
            "rows": len(part),
            "keys": set(part["review"].map(normalize)),
        }

    report: dict[str, object] = {
        "reference": str(CHN_PATH),
        "reference_rows": len(chn),
        "note": "与 test 的重叠仅用于排除性评估，不用于任何模型、阈值或校准调整",
    }

    kaggle = audit_kaggle(kaggle_path, chn_keys, chn_shingles)
    maide = audit_maide(maide_path, chn_keys, chn_shingles)
    for name, audit in (("kaggle", kaggle), ("maide", maide)):
        usable = audit["usable"]
        keys = usable["review"].map(normalize)
        per_split = {}
        for split, info in split_overlap.items():
            hit = int(keys.isin(info["keys"]).sum())
            per_split[split] = {
                "rows": info["rows"],
                "exact_match_rows": hit,
                "ratio_of_split": round(hit / info["rows"], 4),
            }
        audit["report"]["exact_overlap_per_fixed_split"] = per_split
        report[name] = audit["report"]

    kaggle_sample = stratified_sample(kaggle["usable"], "label", n_per_cell=8)
    maide_sample = stratified_sample(maide["usable"], "Sentiment", n_per_cell=6)
    kaggle_sample.to_csv(out_dir / "kaggle_review_sample.csv", index=False)
    maide_sample.to_csv(out_dir / "maide_review_sample.csv", index=False)
    report["manual_review_samples"] = {
        "kaggle_review_sample.csv": len(kaggle_sample),
        "maide_review_sample.csv": len(maide_sample),
    }

    (out_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("EXTERNAL DATA AUDIT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
