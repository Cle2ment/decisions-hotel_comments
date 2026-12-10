"""在 validation 逐条预测上拟合保方向置信度校准器（分层 5 折 OOF 评估）。

用法:
    uv run python scripts/fit_direction_calibrator.py \
        --predictions artifacts/runs/deep_optimization/performance/gated_fp32/validation_predictions.csv \
        --out-dir artifacts/final/laya/direction_calibration

输入为 evaluate 写出的逐条预测 CSV（需含 ``label`` 与 ``prob_positive`` 列）。
流程：分层 5 折 OOF，逐折仅在其余折上拟合
``DirectionPreservingCalibrator``，记录整体校准前/后 Accuracy / Macro-F1 /
两类召回率 / ECE，以及标签翻转数（``(p >= threshold)`` 前后不一致的条数，
方向保持结构下必须为 0，否则报错）。随后在全部 validation 上拟合最终
校准器并保存：

- ``<out-dir>/direction_isotonic.joblib``：DirectionPreservingCalibrator
- ``<out-dir>/metrics.json``：OOF 校准前/后指标、翻转数与配置
- ``<out-dir>/config.json``：拟合配置（输入、折数、种子、阈值、拟合范围）

``predict`` 与 ``calibrate`` 等价（threshold=0.5），已拟合模型可直接作为
fusion ``calibration_method="direction_isotonic"`` 的 calibration_model。

禁止在 test 预测上运行：输入文件名（主名）或输出路径含 "test" 直接拒绝。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        required=True,
        help="validation 逐条预测 CSV（含 label,prob_positive 列）",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="决策阈值（默认 0.5）：pred = prob_positive >= threshold",
    )
    args = parser.parse_args()

    if args.folds < 2:
        print(f"--folds 必须 >= 2，得到 {args.folds}", file=sys.stderr)
        return 2
    if not (0.0 < args.threshold < 1.0):
        print(f"--threshold 必须位于 (0,1)，得到 {args.threshold}", file=sys.stderr)
        return 2

    pred_path = Path(args.predictions)
    out_dir = Path(args.out_dir)
    for label, path in (("输入", pred_path), ("输出", out_dir)):
        if "test" in path.stem.lower():
            print(
                f"拒绝在疑似 test 预测上拟合校准器（{label}路径含 'test'）: {path}",
                file=sys.stderr,
            )
            return 2
    if not pred_path.exists():
        print(f"预测文件不存在: {pred_path}", file=sys.stderr)
        return 2

    import numpy as np
    import pandas as pd

    from hotel_sentiment.calibration import (
        DirectionPreservingCalibrator,
        direction_oof_probs,
        save_isotonic,
    )
    from hotel_sentiment.metrics import compute_metrics

    df = pd.read_csv(pred_path)
    missing = {"label", "prob_positive"} - set(df.columns)
    if missing:
        print(f"{pred_path} 缺少列 {sorted(missing)}", file=sys.stderr)
        return 2
    labels = df["label"].astype(int).tolist()
    probs = df["prob_positive"].astype(float).to_numpy()

    try:
        oof = direction_oof_probs(
            probs,
            labels,
            n_splits=args.folds,
            seed=args.seed,
            threshold=args.threshold,
        )
    except ValueError as exc:
        print(f"数据不适合 {args.folds} 折 OOF: {exc}", file=sys.stderr)
        return 2

    # 方向保持不变量：校准前后按同一阈值判类必须逐位一致（翻转数必须为 0）
    pred_before = (probs >= args.threshold).astype(int)
    pred_after = (oof >= args.threshold).astype(int)
    flips = int(np.sum(pred_before != pred_after))
    if flips != 0:
        print(f"标签翻转数应为 0，实际 {flips}（方向保持校准异常）", file=sys.stderr)
        return 2

    raw_metrics = compute_metrics(labels, probs)
    oof_metrics = compute_metrics(labels, oof)

    out_dir.mkdir(parents=True, exist_ok=True)
    model = DirectionPreservingCalibrator().fit(
        probs, labels, threshold=args.threshold
    )  # 最终在全部 validation 上拟合
    model_path = save_isotonic(model, out_dir / "direction_isotonic.joblib")

    config = {
        "method": "direction_isotonic",
        "sklearn_params": {
            "out_of_bounds": "clip",
            "y_min": 0.5,
            "y_max": 1.0,
        },
        "predictions_csv": str(pred_path),
        "n_samples": len(df),
        "folds": args.folds,
        "seed": args.seed,
        "threshold": args.threshold,
        "fit_scope": (
            "full_validation（OOF 仅用于评估；最终模型用全部 validation 拟合 confidence"
            " -> 正确率，calibrate 保持 0.5 阈值两侧类别不变）"
        ),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    metrics = {
        "config": config,
        "oof_raw": raw_metrics,
        "oof_calibrated": oof_metrics,
        "label_flips": flips,
        "artifacts": {"model": str(model_path)},
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"[oof-raw] acc={raw_metrics['accuracy']:.4f} "
        f"macro_f1={raw_metrics['macro_f1']:.4f} ece={raw_metrics['ece']:.4f}"
    )
    print(
        f"[oof-direction] acc={oof_metrics['accuracy']:.4f} "
        f"macro_f1={oof_metrics['macro_f1']:.4f} ece={oof_metrics['ece']:.4f} "
        f"label_flips={flips}"
    )
    print(f"model={model_path}")
    print("FIT DIRECTION CALIBRATOR OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
