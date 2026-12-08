"""Generate report figures from completed Pass 1 artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.visualization import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_reliability_diagram,
    plot_training_history,
)

ROOT = Path(__file__).resolve().parents[2]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=ROOT / "artifacts/runs/pass1")
    parser.add_argument(
        "--baseline-dir", type=Path, default=ROOT / "artifacts/baseline"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts/figures/pass1"
    )
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    args = parser.parse_args()

    history = _read_json(args.run_dir / "history.json")["val_history"]
    baseline_metrics = _read_json(args.baseline_dir / "metrics.json")["splits"][
        args.split
    ]
    laya_metrics = _read_json(
        args.run_dir / "evaluation" / f"{args.split}_metrics.json"
    )
    laya_rows = pd.read_csv(
        args.run_dir / "evaluation" / f"{args.split}_predictions.csv"
    )

    outputs = [
        plot_training_history(history, args.output_dir / "training_loss.png"),
        plot_confusion_matrix(
            laya_rows["label"].tolist(),
            laya_rows["prediction"].tolist(),
            args.output_dir / f"{args.split}_confusion_matrix.png",
        ),
        plot_reliability_diagram(
            laya_rows["label"].tolist(),
            laya_rows["prob_positive"].tolist(),
            args.output_dir / f"{args.split}_reliability.png",
        ),
        plot_metric_comparison(
            {"TF-IDF + Logistic": baseline_metrics, "Laya": laya_metrics},
            args.output_dir / f"{args.split}_metric_comparison.png",
        ),
    ]
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
