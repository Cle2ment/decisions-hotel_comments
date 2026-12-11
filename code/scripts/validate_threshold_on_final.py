"""在独立 validation 上检验 OOF 初筛得到的决策阈值。

OOF 初筛阈值为 0.5525（fold 中位数），本脚本只读取已保存的 final 模型
原始融合概率，不训练、不访问内部 test，也不修改任何生产配置。

用法（在 code/ 下执行）::

    uv run python scripts/validate_threshold_on_final.py
"""

from __future__ import annotations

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
OUT = ROOT / "artifacts/decision_pipeline/threshold_final_validation.json"


def metrics_block(labels: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = predict_labels(prob, threshold)
    recalls = per_class_recall(labels, pred)
    return {
        "threshold": threshold,
        "accuracy": accuracy(labels, pred),
        "macro_f1": macro_f1(labels, pred),
        "negative_recall": recalls["negative_recall"],
        "positive_recall": recalls["positive_recall"],
        "ece_raw": expected_calibration_error(labels, prob, threshold=threshold),
        "fp": int(np.sum((labels == 0) & (pred == 1))),
        "fn": int(np.sum((labels == 1) & (pred == 0))),
    }


def main() -> int:
    frame = pd.read_csv(ROOT / "artifacts/pilots/gate_validation_probs.csv")
    labels = frame.label.to_numpy(dtype=int)
    prob = frame.p_fixed.to_numpy(dtype=float)
    thresholds = [0.5, 0.55, 0.5525, 0.555]
    results = [metrics_block(labels, prob, t) for t in thresholds]

    base = predict_labels(prob, 0.5)
    candidate = predict_labels(prob, 0.5525)
    rng = np.random.default_rng(2026)
    deltas = np.empty(2000, dtype=np.float64)
    for i in range(2000):
        idx = rng.integers(0, labels.size, labels.size)
        y = labels[idx]
        deltas[i] = macro_f1(y, candidate[idx]) - macro_f1(y, base[idx])

    out = {
        "input": "artifacts/pilots/gate_validation_probs.csv（final 原始融合概率）",
        "n_samples": int(labels.size),
        "results": results,
        "delta_0.5525_minus_0.5": {
            "macro_f1": results[2]["macro_f1"] - results[0]["macro_f1"],
            "positive_recall": results[2]["positive_recall"]
            - results[0]["positive_recall"],
            "negative_recall": results[2]["negative_recall"]
            - results[0]["negative_recall"],
        },
        "paired_bootstrap": {
            "rounds": 2000,
            "seed": 2026,
            "mean": float(deltas.mean()),
            "p05": float(np.percentile(deltas, 5)),
            "p95": float(np.percentile(deltas, 95)),
            "p_improve": float((deltas > 0).mean()),
        },
        "note": "阈值>0.5时若被采纳，需按新阈值重新拟合保方向校准器；本检验不修改生产配置",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("THRESHOLD VALIDATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
