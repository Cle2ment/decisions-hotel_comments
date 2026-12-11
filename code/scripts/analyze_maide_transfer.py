"""汇总 MAiDE-up 迁移评估：整体指标、分面/评分带分解与内部 test 对比。

只读取已生成的预测与原始 CSV，不再推理。输出
``artifacts/external_audit/transfer_summary.json``。

用法（在 code/ 下执行）::

    uv run python scripts/analyze_maide_transfer.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metrics import (
    accuracy,
    expected_calibration_error,
    macro_f1,
    per_class_recall,
    predict_labels,
)

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "artifacts/external_audit"


def metrics_block(labels: np.ndarray, prob: np.ndarray) -> dict:
    pred = predict_labels(prob)
    recalls = per_class_recall(labels, pred)
    return {
        "n_samples": int(labels.size),
        "accuracy": accuracy(labels, pred),
        "macro_f1": macro_f1(labels, pred),
        "negative_recall": recalls["negative_recall"],
        "positive_recall": recalls["positive_recall"],
        "ece": expected_calibration_error(labels, prob),
        "n_errors": int(np.sum(pred != labels)),
    }


def load_frame() -> pd.DataFrame:
    raw = pd.read_csv(AUDIT / "maide_up_all_data.csv")
    real = raw[(raw.Review_Language == "Chinese") & (raw.source == 0)].copy()
    up = real.Upside_Review.fillna("").astype(str)
    down = real.Downside_Review.fillna("").astype(str)
    real["review"] = (up + " " + down).str.strip()
    real = real[real.review != ""].reset_index(drop=True)
    real["id"] = [f"maide-{i + 1:06d}" for i in range(len(real))]
    real["label"] = (real.Sentiment == "POS").astype(int)
    real["has_upside"] = (up[real.index] != "").to_numpy()
    real["has_downside"] = (down[real.index] != "").to_numpy()
    real["group"] = np.where(
        real.has_upside & real.has_downside,
        "both",
        np.where(real.has_upside, "upside_only", "downside_only"),
    )
    pred = pd.read_csv(AUDIT / "transfer/maide_cn_real_predictions.csv")
    return real.merge(pred[["id", "prob_positive", "prediction", "correct"]], on="id")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(AUDIT / "transfer_summary.json"))
    args = parser.parse_args()

    frame = load_frame()
    labels = frame["label"].to_numpy(dtype=int)
    prob = frame["prob_positive"].to_numpy(dtype=float)
    summary: dict[str, object] = {
        "overall": metrics_block(labels, prob),
        "internal_test_reference": json.loads(
            (ROOT / "artifacts/final/laya/evaluation/test_metrics.json").read_text(
                encoding="utf-8"
            )
        ),
    }
    summary["internal_test_reference"] = {
        k: summary["internal_test_reference"][k]
        for k in (
            "n_samples",
            "accuracy",
            "macro_f1",
            "negative_recall",
            "positive_recall",
            "ece",
            "latency",
        )
    }

    by_group = {}
    for name, part in frame.groupby("group"):
        by_group[name] = metrics_block(
            part["label"].to_numpy(dtype=int),
            part["prob_positive"].to_numpy(dtype=float),
        )
    summary["by_side_group"] = by_group

    frame["score_band"] = pd.cut(frame.Review_Score, [0, 4, 7, 10], include_lowest=True)
    by_band = {}
    for name, part in frame.groupby("score_band", observed=True):
        by_band[str(name)] = metrics_block(
            part["label"].to_numpy(dtype=int),
            part["prob_positive"].to_numpy(dtype=float),
        )
    summary["by_score_band"] = by_band

    clear = frame[(frame.Review_Score <= 4) | (frame.Review_Score > 7)]
    summary["clear_label_subset"] = {
        "definition": "Review_Score<=4（明确负向）或 >7（明确正向），排除 4–7 分混合评论",
        **metrics_block(
            clear["label"].to_numpy(dtype=int),
            clear["prob_positive"].to_numpy(dtype=float),
        ),
    }

    neg = frame[frame.label == 0]
    neg_by_upside = {}
    for has_up, part in neg.groupby("has_upside"):
        neg_by_upside[str(bool(has_up))] = metrics_block(
            part["label"].to_numpy(dtype=int),
            part["prob_positive"].to_numpy(dtype=float),
        )
    summary["negative_by_upside_presence"] = neg_by_upside

    Path(args.out).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("TRANSFER ANALYSIS OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
