"""准备 ChnSentiCorp_htl_all 的确定性分层划分。

用法（在 code/ 目录下）:
    python scripts/prepare_data.py \
        --input ../vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv \
        --output-dir ../artifacts/data --seed 42

输出: ``{output_dir}/train.csv, validation.csv, test.csv, audit.json``
（列: id,review,label；同一 seed 重复运行结果完全一致）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许未安装包时直接以脚本方式运行（code/ 为项目根）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.data import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RATIOS,
    DEFAULT_SEED,
    DEFAULT_SOURCE,
    load_raw,
    prepare_splits,
    write_splits,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_SOURCE,
        help="原始 CSV（字段 label,review；1 正 0 负）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录（train/validation/test.csv 与 audit.json）",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=list(DEFAULT_RATIOS),
        metavar=("TRAIN", "VAL", "TEST"),
        help="train/validation/test 比例，和必须为 1",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    df = load_raw(args.input)
    result = prepare_splits(df, seed=args.seed, ratios=tuple(args.ratios))
    written = write_splits(result, args.output_dir, source_path=args.input)

    audit = result.audit
    print(f"读取 {args.input}: {len(df)} 行")
    for name in ("train", "validation", "test"):
        s = audit["splits"][name]
        print(
            f"  {name:<10} {s['rows']:>5} 行 "
            f"(正 {s['positive']} / 负 {s['negative']}, 空评论 {s['empty_reviews']}) "
            f"-> {written[name]}"
        )
    print(f"  泄漏检查: {audit['checks']}")
    print(f"  审计文件: {written['audit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
