"""训练 TF-IDF + LogisticRegression 基线并输出验证/测试指标。

用法（在 code/ 目录下）:
    python scripts/run_baseline.py \
        --data-dir ../artifacts/data --output-dir ../artifacts/baseline --seed 42

输入:  ``{data-dir}/train.csv, validation.csv, test.csv``（prepare_data.py 产物）
输出:  ``{output-dir}/baseline_tfidf_logreg.joblib``、``validation_predictions.csv``、
      ``test_predictions.csv``、``metrics.json``、``config.json``。

最终基线（Pass 2 仅用 validation 选定，禁止再调参）:
    python scripts/run_baseline.py --data-dir ../artifacts/data \
        --output-dir ../artifacts/final/baseline \
        --ngram-range 1 3 --C 4.0 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.metrics import DEFAULT_N_BINS, DEFAULT_THRESHOLD

DEFAULT_SEED = 42

DEFAULT_DATA_DIR = Path("artifacts/data")
DEFAULT_OUTPUT_DIR = Path("artifacts/baseline")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="prepare_data.py 的输出目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="模型、逐条预测与 metrics.json 的输出目录",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument(
        "--ngram-range",
        type=int,
        nargs=2,
        default=[1, 2],
        metavar=("MIN", "MAX"),
        help="字符 n-gram 范围（默认 1 2）",
    )
    parser.add_argument(
        "--C", type=float, default=1.0, help="LogisticRegression 正则强度倒数"
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced"],
        default=None,
        help="类别权重（缺省不加权）",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="正类判定阈值"
    )
    parser.add_argument(
        "--n-bins", type=int, default=DEFAULT_N_BINS, help="ECE 等宽分箱数"
    )
    parser.add_argument(
        "--no-latency",
        action="store_true",
        help="跳过逐条延迟测量（快速冒烟时使用）",
    )
    return parser.parse_args(argv)


def _load_split(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到 {path}，请先运行 scripts/prepare_data.py")
    df = pd.read_csv(path, encoding="utf-8")
    df["review"] = df["review"].fillna("").astype(str)
    return df


def main(argv=None) -> int:
    args = parse_args(argv)
    # 延迟导入：baseline 依赖 scikit-learn/joblib，保证 --help 在无依赖环境也可用。
    from hotel_sentiment.baseline import run_baseline

    train_df = _load_split(args.data_dir, "train")
    validation_df = _load_split(args.data_dir, "validation")
    test_df = _load_split(args.data_dir, "test")

    metrics = run_baseline(
        train_df,
        validation_df,
        test_df,
        output_dir=args.output_dir,
        seed=args.seed,
        threshold=args.threshold,
        n_bins=args.n_bins,
        measure_latency=not args.no_latency,
        ngram_range=tuple(args.ngram_range),
        C=args.C,
        class_weight=args.class_weight,
    )
    config = {
        "seed": args.seed,
        "threshold": args.threshold,
        "n_bins": args.n_bins,
        "ngram_range": list(args.ngram_range),
        "C": args.C,
        "class_weight": args.class_weight,
        "data_dir": str(args.data_dir),
        "measure_latency": not args.no_latency,
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"训练 {len(train_df)} 行 -> {args.output_dir}")
    for name in ("validation", "test"):
        m = metrics["splits"][name]
        line = (
            f"  {name:<10} acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
            f"recall(neg/pos)={m['negative_recall']:.4f}/{m['positive_recall']:.4f} "
            f"ece={m['ece']:.4f}"
        )
        if "latency" in m:
            line += f" latency_mean={m['latency']['mean_ms']:.3f}ms"
        print(line)
    print(json.dumps(metrics["artifacts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
