"""小规模基线对照：6 个固定候选，仅用 validation 选择 Macro-F1。

用法（在 code/ 目录下）:
    python scripts/tune_baseline.py \
        --data-dir ../artifacts/data --output-dir ../artifacts/baseline_candidates

规则:
- 只用 train 拟合、validation 评估；本脚本绝不读取 test.csv；
- 候选 A 与 Pass 1 配置一致，直接复用其 validation 产物（不重训）；
- 每个候选保存模型、validation 逐条预测和 summary.json；
- 汇总 ranking.json：按 validation Macro-F1 降序，并列时 ECE 升序。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.metrics import DEFAULT_N_BINS, DEFAULT_THRESHOLD

DEFAULT_SEED = 42
DEFAULT_DATA_DIR = Path("artifacts/data")
DEFAULT_OUTPUT_DIR = Path("artifacts/baseline_candidates")
DEFAULT_REUSE_A_DIR = Path("artifacts/baseline")

# 固定候选清单（name -> pipeline 参数）；A 为 Pass 1 已训配置。
CANDIDATES: dict[str, dict] = {
    "A": {"ngram_range": (1, 2), "C": 1.0, "class_weight": None},
    "B": {"ngram_range": (1, 3), "C": 1.0, "class_weight": None},
    "C": {"ngram_range": (1, 3), "C": 2.0, "class_weight": None},
    "D": {"ngram_range": (1, 3), "C": 4.0, "class_weight": None},
    "E": {"ngram_range": (2, 4), "C": 2.0, "class_weight": None},
    "F": {"ngram_range": (1, 3), "C": 2.0, "class_weight": "balanced"},
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reuse-a-from",
        type=Path,
        default=DEFAULT_REUSE_A_DIR,
        help="候选 A 复用的 Pass 1 产物目录（含模型与 validation_predictions.csv）",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    parser.add_argument(
        "--no-latency", action="store_true", help="跳过逐条延迟测量（冒烟用）"
    )
    return parser.parse_args(argv)


def _load_split(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到 {path}，请先运行 scripts/prepare_data.py")
    df = pd.read_csv(path, encoding="utf-8")
    df["review"] = df["review"].fillna("").astype(str)
    return df


def _reuse_a(reuse_dir: Path, cand_dir: Path, n_bins: int, threshold: float) -> dict:
    """复用 Pass 1 候选 A 产物：拷贝模型与 validation 预测，复算统一口径指标。"""
    from hotel_sentiment.metrics import compute_metrics

    src_pred = reuse_dir / "validation_predictions.csv"
    src_model = reuse_dir / "baseline_tfidf_logreg.joblib"
    if not src_pred.exists() or not src_model.exists():
        raise FileNotFoundError(f"候选 A 复用产物缺失于 {reuse_dir}")
    cand_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_model, cand_dir / "model.joblib")
    shutil.copy2(src_pred, cand_dir / "validation_predictions.csv")

    pred = pd.read_csv(src_pred, encoding="utf-8")
    latencies = pred["latency_ms"] if "latency_ms" in pred.columns else None
    return compute_metrics(
        pred["label"],
        pred["prob_positive"],
        threshold=threshold,
        n_bins=n_bins,
        latency_ms=latencies,
    )


def evaluate_candidate(
    name: str,
    config: dict,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    output_dir: Path,
    seed: int,
    threshold: float,
    n_bins: int,
    measure_latency: bool,
) -> dict:
    """训练单个候选并在 validation 上评估（不接触 test）。"""
    from hotel_sentiment.baseline import run_validation, save_model, train

    cand_dir = output_dir / name
    cand_dir.mkdir(parents=True, exist_ok=True)
    model = train(
        train_df["review"],
        train_df["label"],
        seed=seed,
        ngram_range=config["ngram_range"],
        C=config["C"],
        class_weight=config["class_weight"],
    )
    save_model(model, cand_dir / "model.joblib")
    metrics = run_validation(
        model,
        validation_df,
        cand_dir,
        threshold=threshold,
        n_bins=n_bins,
        measure_latency=measure_latency,
    )
    return metrics


def rank_candidates(summaries: dict[str, dict]) -> list[dict]:
    """按 validation Macro-F1 降序、并列时 ECE 升序排序。"""
    entries = [
        {
            "name": name,
            "macro_f1": s["macro_f1"],
            "ece": s["ece"],
            "accuracy": s["accuracy"],
            "negative_recall": s["negative_recall"],
            "positive_recall": s["positive_recall"],
        }
        for name, s in summaries.items()
    ]
    return sorted(entries, key=lambda e: (-e["macro_f1"], e["ece"]))


def main(argv=None) -> int:
    args = parse_args(argv)
    train_df = _load_split(args.data_dir, "train")
    validation_df = _load_split(args.data_dir, "validation")
    # 注意：本脚本刻意不加载 test.csv。

    summaries: dict[str, dict] = {}
    for name, config in CANDIDATES.items():
        cand_dir = args.output_dir / name
        if name == "A":
            metrics = _reuse_a(args.reuse_a_from, cand_dir, args.n_bins, args.threshold)
            reused = True
        else:
            metrics = evaluate_candidate(
                name,
                config,
                train_df,
                validation_df,
                args.output_dir,
                seed=args.seed,
                threshold=args.threshold,
                n_bins=args.n_bins,
                measure_latency=not args.no_latency,
            )
            reused = False
        summary = {
            "name": name,
            "config": {
                "ngram_range": list(config["ngram_range"]),
                "C": config["C"],
                "class_weight": config["class_weight"],
                "seed": args.seed,
            },
            "reused_from_pass1": reused,
            "validation": metrics,
        }
        (cand_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summaries[name] = metrics
        print(
            f"  {name}: ngram={config['ngram_range']} C={config['C']} "
            f"cw={config['class_weight']} -> val macro_f1={metrics['macro_f1']:.4f} "
            f"ece={metrics['ece']:.4f} "
            f"recall(neg/pos)={metrics['negative_recall']:.4f}/"
            f"{metrics['positive_recall']:.4f}" + (" [复用 Pass 1]" if reused else "")
        )

    ranking = rank_candidates(summaries)
    best = ranking[0]["name"]
    payload = {
        "seed": args.seed,
        "selection": "validation macro_f1 desc, tie-break ece asc",
        "test_evaluated": False,
        "best": best,
        "ranking": ranking,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ranking.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"最佳候选: {best} -> {args.output_dir / best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
