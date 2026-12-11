"""把 MAiDE-up 真实中文酒店评论整理成评测输入 CSV（不进入固定划分）。

只取 ``Review_Language=Chinese`` 且 ``source=0``（真实评论），拼接
``Upside_Review`` 与 ``Downside_Review``，``Sentiment`` POS→1、NEG→0。
输出到 ``artifacts/external_audit/transfer_data/maide_cn_real.csv``，
供 ``scripts/evaluate_laya.py --data-dir ... --splits maide_cn_real`` 使用。

用法（在 code/ 下执行）::

    uv run python scripts/prepare_maide_eval.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default=str(ROOT / "artifacts/external_audit/maide_up_all_data.csv")
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts/external_audit/transfer_data/maide_cn_real.csv"),
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    real = frame[
        (frame["Review_Language"] == "Chinese") & (frame["source"] == 0)
    ].copy()
    upside = real["Upside_Review"].fillna("").astype(str)
    downside = real["Downside_Review"].fillna("").astype(str)
    real["review"] = (upside + " " + downside).str.strip()
    real = real[real["review"] != ""].reset_index(drop=True)
    if not set(real["Sentiment"]) <= {"POS", "NEG"}:
        raise SystemExit("Sentiment 含 POS/NEG 之外的取值，需先确认标签口径")

    out = pd.DataFrame(
        {
            "id": [f"maide-{i + 1:06d}" for i in range(len(real))],
            "review": real["review"],
            "label": (real["Sentiment"] == "POS").astype(int),
        }
    )
    if out["id"].duplicated().any() or len(out) == 0:
        raise SystemExit("生成的评测输入 id 重复或为空")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(
        f"rows={len(out)} pos={int(out['label'].sum())} "
        f"neg={int((out['label'] == 0).sum())} -> {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
