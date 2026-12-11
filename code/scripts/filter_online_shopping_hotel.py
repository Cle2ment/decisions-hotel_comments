"""从 online_shopping_10_cats 酒店类中筛出“较长且含双向表达”的候选评论。

筛选链（全部只读，结果写入 artifacts/external_audit/）：
1. 去掉与 ChnSentiCorp_htl_all 空白归一化后的精确重复；
2. 去掉与审核版共享 20 字片段的近似重复；
3. 去掉携程页脚等模板噪声；
4. 评论长度 >= 40 字；
5. 含转折标记，或同时含正向与负向线索词（双向表达）。

输出：候选 CSV、逐阶段计数 JSON。与 test 的重叠只用于排除，不用于调参。

用法（在 code/ 下执行）::

    uv run python scripts/filter_online_shopping_hotel.py
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor/ChineseNlpCorpus/datasets"
OUT_DIR = ROOT / "artifacts/external_audit"
SHINGLE = 20

CONTRAST = (
    "但是",
    "但",
    "不过",
    "然而",
    "却",
    "只是",
    "就是",
    "可惜",
    "遗憾",
    "虽然",
    "尽管",
    "即使",
    "反而",
    "反倒",
    "唯一",
)
POS_CUES = (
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
NEG_CUES = (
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
FOOTER = re.compile(r"免费注册|网站导航|诚聘英才|广告业务|ctrip\.com")


def normalize(text: object) -> str:
    return re.sub(r"\s+", "", str(text if text is not None else "")).strip()


def shingle_set(texts: pd.Series) -> set[str]:
    out: set[str] = set()
    for raw in texts.fillna("").astype(str):
        t = normalize(raw)
        for i in range(0, max(1, len(t) - SHINGLE + 1), SHINGLE):
            out.add(t[i : i + SHINGLE])
    return out


def shares_shingle(text: str, shingles: set[str]) -> bool:
    t = normalize(text)
    return any(
        t[i : i + SHINGLE] in shingles
        for i in range(0, max(1, len(t) - SHINGLE + 1), SHINGLE)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-length", type=int, default=40)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    chn = pd.read_csv(VENDOR / "ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv")
    chn_keys = set(chn.review.map(normalize))
    chn_shingles = shingle_set(chn.review)

    with zipfile.ZipFile(
        VENDOR / "online_shopping_10_cats/online_shopping_10_cats.zip"
    ) as z:
        shop = pd.read_csv(z.open("online_shopping_10_cats.csv"))
    hotel = shop[shop.cat == "酒店"].copy()
    hotel["text"] = hotel.review.fillna("").astype(str)

    stages: list[dict[str, object]] = []

    def record(name: str, frame: pd.DataFrame) -> None:
        stages.append(
            {
                "stage": name,
                "rows": len(frame),
                "positive": int((frame.label == 1).sum()),
                "negative": int((frame.label == 0).sum()),
            }
        )

    record("hotel_all", hotel)
    hotel = hotel[~hotel.review.map(normalize).isin(chn_keys)].copy()
    record("after_exact_dedup", hotel)
    hotel = hotel[~hotel.text.map(lambda t: shares_shingle(t, chn_shingles))].copy()
    record("after_near_dedup", hotel)
    hotel = hotel[~hotel.text.str.contains(FOOTER, na=False)].copy()
    record("after_footer_filter", hotel)
    hotel = hotel[hotel.text.str.len() >= args.min_length].copy()
    record(f"after_length>={args.min_length}", hotel)

    has_contrast = hotel.text.map(lambda t: any(k in t for k in CONTRAST))
    has_pos = hotel.text.map(lambda t: any(k in t for k in POS_CUES))
    has_neg = hotel.text.map(lambda t: any(k in t for k in NEG_CUES))
    mixed = has_contrast | (has_pos & has_neg)
    candidates = hotel[mixed].copy()
    candidates["has_contrast"] = has_contrast[mixed].to_numpy()
    candidates["has_pos_cue"] = has_pos[mixed].to_numpy()
    candidates["has_neg_cue"] = has_neg[mixed].to_numpy()
    candidates["length"] = candidates.text.str.len()
    record("mixed_candidates", candidates)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = candidates.reset_index().rename(columns={"index": "source_index"})
    out = out[
        [
            "source_index",
            "label",
            "text",
            "length",
            "has_contrast",
            "has_pos_cue",
            "has_neg_cue",
        ]
    ]
    out.insert(0, "id", [f"shop-hotel-{i + 1:05d}" for i in range(len(out))])
    out.to_csv(out_dir / "online_shopping_hotel_mixed_candidates.csv", index=False)

    lengths = candidates.text.str.len()
    report = {
        "criteria": {
            "min_length": args.min_length,
            "contrast_tokens": list(CONTRAST),
            "positive_cues": list(POS_CUES),
            "negative_cues": list(NEG_CUES),
            "rule": "转折标记命中，或同时命中正/负线索词",
        },
        "stages": stages,
        "candidate_length": {
            "mean": round(float(lengths.mean()), 2) if len(lengths) else 0.0,
            "p50": float(np.percentile(lengths, 50)) if len(lengths) else 0.0,
            "p90": float(np.percentile(lengths, 90)) if len(lengths) else 0.0,
        },
        "contrast_only": int(
            (has_contrast[mixed] & ~(has_pos[mixed] & has_neg[mixed])).sum()
        ),
        "cue_both_only": int(
            (~has_contrast[mixed] & has_pos[mixed] & has_neg[mixed]).sum()
        ),
        "note": "与审核版的重叠仅用于排除；候选集仍需人工审核标签口径",
    }
    (out_dir / "online_shopping_hotel_filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("FILTER OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
