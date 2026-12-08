"""否定／转折／失败案例分析入口（默认只处理 validation，禁止用于 test 调参）。

用法:
    uv run python scripts/analyze_errors.py \
        [--predictions artifacts/runs/pass1/evaluation/validation_predictions.csv] \
        [--split validation] [--out artifacts/analysis/pass1_validation]

输出到 <out>/ 下：slice_metrics.json、slice_predictions.csv、failure_cases.csv。
分片规则为透明字符串候选规则，非人工金标，详见 hotel_sentiment.analysis docstring。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PREDICTIONS = (
    ROOT / "artifacts" / "runs" / "pass1" / "evaluation" / "validation_predictions.csv"
)
DEFAULT_OUT = ROOT / "artifacts" / "analysis" / "pass1_validation"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="否定/转折/失败案例分析（规则候选，非人工金标）"
    )
    parser.add_argument(
        "--predictions",
        default=str(DEFAULT_PREDICTIONS),
        help="预测 CSV，需含 id,review,label,prob_positive,prediction,confidence,correct",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["validation"],
        help="只允许 validation；test 结果不得用于调整规则或阈值",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录")
    args = parser.parse_args()

    if "test" in Path(args.predictions).name.lower():
        print(
            "拒绝运行：输入文件名含 test。本分析仅允许在 validation 上运行，"
            "禁止用 test 调整规则。",
            file=sys.stderr,
        )
        return 2

    from hotel_sentiment.analysis import analyze_csv

    try:
        reports = analyze_csv(args.predictions, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"分析失败: {exc}", file=sys.stderr)
        return 2

    print(f"split={args.split} predictions={args.predictions} out={args.out}")
    for name, rep in reports.items():
        r = rep.to_dict()
        flag = "" if rep.sufficient_sample else " [样本不足,指标仅供参考]"
        acc = f"{r['accuracy']:.4f}" if r["accuracy"] is not None else "n/a"
        f1 = f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "n/a"
        ece = f"{r['ece']:.4f}" if r["ece"] is not None else "n/a"
        print(
            f"[{name}] n={r['n']} acc={acc} macro_f1={f1} "
            f"neg_recall={r['negative_recall']} pos_recall={r['positive_recall']} "
            f"ece={ece} mean_conf={r['mean_confidence']} errors={r['n_errors']}{flag}"
        )
        print(json.dumps(r, ensure_ascii=False))
    print("ANALYZE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
