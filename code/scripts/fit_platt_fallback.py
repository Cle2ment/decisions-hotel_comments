"""在 confidence_fallback 回退子集上拟合 Platt 校准器（分层 5 折 OOF 评估）。

用法:
    uv run python scripts/fit_platt_fallback.py \
        --laya-predictions artifacts/runs/deep_optimization/performance/gated_fp32/validation_predictions.csv \
        --baseline-predictions artifacts/final/baseline/validation_predictions.csv \
        --confidence-threshold 0.9 \
        --out-dir artifacts/final/laya/platt_fallback

输入为两个逐条预测 CSV（均需含 ``id``、``label``、``prob_positive`` 列），
按 id 对齐后取 Laya confidence = max(p, 1-p)；mask = confidence < threshold，
即 confidence_fallback 模式下回退到 baseline 的行。仅在该回退子集上，
以 baseline prob_positive 与 label 做分层 5 折 OOF Platt 校准，并记录
"仅校准回退行、其余行保持 Laya 原概率"后的整体指标（与推理时
``fusion.calibration_scope='fallback_only'`` 同口径）；随后在全部回退子集上
拟合最终 Platt 校准器保存：

- ``<out-dir>/platt_fallback.joblib``：PlattCalibrator（仅用于回退行）
- ``<out-dir>/metrics.json``：校准前/后整体指标与配置
- ``<out-dir>/config.json``：拟合配置

禁止在 test 预测上运行：任一输入文件名（主名）含 "test" 直接拒绝。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--laya-predictions",
        required=True,
        help="Laya 逐条预测 CSV（含 id,label,prob_positive 列）",
    )
    parser.add_argument(
        "--baseline-predictions",
        required=True,
        help="baseline 逐条预测 CSV（含 id,label,prob_positive 列）",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.9,
        help="回退判定阈值：Laya confidence=max(p,1-p) < 阈值时回退（默认 0.9）",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not math.isfinite(args.confidence_threshold) or not (
        0.0 < args.confidence_threshold < 1.0
    ):
        print(
            f"--confidence-threshold 必须位于 (0,1)，得到 {args.confidence_threshold}",
            file=sys.stderr,
        )
        return 2
    if args.folds < 2:
        print(f"--folds 必须 >= 2，得到 {args.folds}", file=sys.stderr)
        return 2

    laya_path = Path(args.laya_predictions)
    base_path = Path(args.baseline_predictions)
    for name, path in (("laya", laya_path), ("baseline", base_path)):
        if "test" in path.stem.lower():
            print(
                f"拒绝在疑似 test 预测上拟合校准器（{name} 文件名含 'test'）: {path}",
                file=sys.stderr,
            )
            return 2
        if not path.exists():
            print(f"{name} 预测文件不存在: {path}", file=sys.stderr)
            return 2
    out_dir = Path(args.out_dir)
    if "test" in out_dir.stem.lower():
        print(f"输出路径禁止包含 'test': {out_dir}", file=sys.stderr)
        return 2

    import numpy as np
    import pandas as pd

    from hotel_sentiment.calibration import fit_platt, platt_oof_probs, save_isotonic
    from hotel_sentiment.metrics import compute_metrics

    REQUIRED_COLS = {"id", "label", "prob_positive"}
    laya = pd.read_csv(laya_path)
    base = pd.read_csv(base_path)
    for name, df, path in (("laya", laya, laya_path), ("baseline", base, base_path)):
        missing = REQUIRED_COLS - set(df.columns)
        if missing:
            print(f"{path} 缺少列 {sorted(missing)}", file=sys.stderr)
            return 2
    if laya["id"].duplicated().any() or base["id"].duplicated().any():
        print("输入 CSV 存在重复 id，无法唯一对齐", file=sys.stderr)
        return 2

    # 按 id 对齐（顺序无关）；要求两侧 id 完全一致且 label 一致
    merged = laya.merge(
        base[["id", "prob_positive"]].rename(columns={"prob_positive": "prob_base"}),
        on="id",
        how="inner",
    )
    if len(merged) != len(laya) or len(laya) != len(base):
        print(
            f"id 对齐失败：laya {len(laya)} 行 / baseline {len(base)} 行 / "
            f"交集 {len(merged)} 行",
            file=sys.stderr,
        )
        return 2
    labels = merged["label"].astype(int).to_numpy()  # merge 后 label 取自 laya 文件
    base_labels = base.set_index("id").loc[merged["id"], "label"].astype(int).to_numpy()
    if not np.array_equal(labels, base_labels):
        print("两侧 CSV 的 label 不一致，疑似不同数据划分", file=sys.stderr)
        return 2

    p_laya = merged["prob_positive"].astype(float).to_numpy()
    p_base = merged["prob_base"].astype(float).to_numpy()
    confidence = np.maximum(p_laya, 1.0 - p_laya)
    mask = confidence < args.confidence_threshold  # 回退行
    if not mask.any():
        print(
            f"阈值 {args.confidence_threshold} 下没有回退行，无需校准",
            file=sys.stderr,
        )
        return 2

    try:
        # 仅在回退子集上做分层 OOF Platt 校准（每折只用其余折拟合，不用 test）
        oof_fallback = platt_oof_probs(
            p_base[mask], labels[mask], n_splits=args.folds, seed=args.seed
        )
    except ValueError as exc:
        print(f"回退子集不适合 {args.folds} 折 OOF: {exc}", file=sys.stderr)
        return 2

    # 整体口径：仅校准回退行，其余行保持 Laya 原概率（与 fallback_only 推理一致）
    fused_raw = np.where(mask, p_base, p_laya)
    fused_calibrated = fused_raw.copy()
    fused_calibrated[mask] = oof_fallback
    oof_raw = compute_metrics(labels, fused_raw)
    oof_calibrated = compute_metrics(labels, fused_calibrated)
    fallback_raw = compute_metrics(labels[mask], p_base[mask])
    fallback_calibrated = compute_metrics(labels[mask], oof_fallback)

    out_dir.mkdir(parents=True, exist_ok=True)
    model = fit_platt(p_base[mask], labels[mask])  # 最终在全部回退子集上拟合
    model_path = save_isotonic(model, out_dir / "platt_fallback.joblib")

    config = {
        "method": "platt",
        "calibration_scope": "fallback_only",
        "lr_params": {"C": 10.0, "max_iter": 2000, "random_state": 13},
        "laya_predictions_csv": str(laya_path),
        "baseline_predictions_csv": str(base_path),
        "confidence_threshold": args.confidence_threshold,
        "n_samples": len(merged),
        "n_fallback": int(mask.sum()),
        "fallback_fraction": float(mask.mean()),
        "folds": args.folds,
        "seed": args.seed,
        "fit_scope": (
            "fallback_subset（仅 confidence<threshold 的回退行，以 baseline 概率拟合；"
            "推理时配合 fusion calibration_scope='fallback_only'）"
        ),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    metrics = {
        "config": config,
        "oof_raw": oof_raw,  # 校准前整体（回退行取 baseline 原概率）
        "oof_calibrated": oof_calibrated,  # 仅校准回退行后的整体
        "fallback_raw": fallback_raw,  # 回退子集校准前（baseline 原概率）
        "fallback_calibrated": fallback_calibrated,  # 回退子集 OOF 校准后
        "artifacts": {"model": str(model_path)},
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"[fallback] n={int(mask.sum())}/{len(mask)} "
        f"({mask.mean():.2%}) threshold={args.confidence_threshold}"
    )
    print(
        f"[oof-raw] acc={oof_raw['accuracy']:.4f} "
        f"macro_f1={oof_raw['macro_f1']:.4f} ece={oof_raw['ece']:.4f}"
    )
    print(
        f"[oof-platt-fallback] acc={oof_calibrated['accuracy']:.4f} "
        f"macro_f1={oof_calibrated['macro_f1']:.4f} "
        f"ece={oof_calibrated['ece']:.4f}"
    )
    print(f"model={model_path}")
    print("FIT PLATT FALLBACK OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
