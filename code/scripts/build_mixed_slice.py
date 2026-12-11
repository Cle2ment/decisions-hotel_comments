"""P0：构建“混合评论”评估切片与基线指标。

产物（均写入 artifacts/external_audit/mixed_slice/）：
- ``mixed_slice_674.csv``：内容规则筛出的 674 条候选（源标签），作为诊断切片；
- ``mixed_slice_metrics.json``：当前 final 模型在该切片上的基线指标、内部 test 参照、
  以及已复核 124 条的标签质量诊断；
- ``mixed_reviewed_107.csv``：复核后可用标签（84 keep + 23 重标），**仅供训练**。

方法学说明：已复核的 124 条是按模型分歧富集的，存在选择偏差，
**不得作为模型错误率的评估集**；674 条切片由文本规则（转折/双向表达）筛出，
与模型行为无关，但其源标签仍有部分未复核，解读时需保留该噪声前提。

用法（在 code/ 下执行）::

    uv run python scripts/build_mixed_slice.py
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
AUDIT = ROOT / "artifacts/external_audit"
OUT = AUDIT / "mixed_slice"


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
        "false_positive": int(np.sum((labels == 0) & (pred == 1))),
        "false_negative": int(np.sum((labels == 1) & (pred == 0))),
    }


def main() -> int:
    candidates = pd.read_csv(AUDIT / "online_shopping_hotel_mixed_candidates.csv")
    review = pd.read_csv(AUDIT / "online_shopping_hotel_mixed_label_review.csv")
    predictions = pd.read_csv(AUDIT / "mixed_eval/mixed_candidates_predictions.csv")

    OUT.mkdir(parents=True, exist_ok=True)

    slice674 = candidates[["id", "text", "label"]].rename(
        columns={"text": "review", "label": "source_label"}
    )
    slice674.to_csv(OUT / "mixed_slice_674.csv", index=False)

    reviewed107 = review[review.ai_decision.isin(["keep", "flip"])][
        ["id", "text", "source_label", "ai_label", "ai_decision", "review_note"]
    ].rename(columns={"text": "review", "ai_label": "label"})
    reviewed107.to_csv(OUT / "mixed_reviewed_107.csv", index=False)

    labels674 = slice674["source_label"].to_numpy(dtype=int)
    baseline674 = metrics_block(labels674, predictions["prob_positive"].to_numpy())

    merged = review.merge(predictions[["id", "prob_positive"]], on="id")
    reviewed = merged[merged.review_status == "reviewed"]
    usable = reviewed[reviewed.ai_decision.isin(["keep", "flip"])]
    corrected = metrics_block(
        usable["ai_label"].to_numpy(dtype=int), usable["prob_positive"].to_numpy()
    )
    source_view = metrics_block(
        usable["source_label"].to_numpy(dtype=int), usable["prob_positive"].to_numpy()
    )

    test_ref = json.loads(
        (ROOT / "artifacts/final/laya/evaluation/test_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    result = {
        "slice_674": {
            "definition": "online_shopping 酒店类去重/去噪后，长度>=40 且含转折或双向表达的 674 条",
            "baseline": baseline674,
        },
        "internal_test_reference": {
            k: test_ref[k]
            for k in (
                "n_samples",
                "accuracy",
                "macro_f1",
                "negative_recall",
                "positive_recall",
                "ece",
            )
        },
        "reviewed_107": {
            "rows": len(reviewed107),
            "positive": int((reviewed107.label == 1).sum()),
            "negative": int((reviewed107.label == 0).sum()),
            "usage": "仅供训练，不作为评估集（按模型分歧富集，存在选择偏差）",
            "diagnostic_metrics_on_corrected_labels": corrected,
            "diagnostic_metrics_on_source_labels": source_view,
        },
        "label_quality": {
            "reviewed": len(reviewed),
            "flip": int((reviewed.ai_decision == "flip").sum()),
            "uncertain": int((reviewed.ai_decision == "uncertain").sum()),
            "note": "切片 674 的源标签未全部复核，指标仅供相对比较",
        },
    }
    (OUT / "mixed_slice_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("MIXED SLICE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
