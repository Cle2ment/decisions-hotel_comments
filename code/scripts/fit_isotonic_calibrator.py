"""在 validation 逐条预测上拟合 isotonic 概率校准器（分层 5 折 OOF 评估）。

用法:
    uv run python scripts/fit_isotonic_calibrator.py \
        --predictions artifacts/final/laya_gated/validation_predictions.csv \
        --out-dir artifacts/final/isotonic

输入为 evaluate 写出的逐条预测 CSV（需含 ``label`` 与 ``prob_positive`` 列）。
流程：分层 5 折 OOF 记录校准前/后 Accuracy / Macro-F1 / 两类召回率 / ECE。
默认随后在全部 validation 上拟合单个最终校准器并保存：

- ``<out-dir>/isotonic.joblib``：IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1)
- ``<out-dir>/metrics.json``：OOF 校准前/后指标与配置
- ``<out-dir>/config.json``：拟合配置（输入、折数、种子、拟合范围）

``--bagged`` 时为降低单模型方差，按与 OOF 相同的分层折分别拟合 5 个模型，
保存为 ``<out-dir>/isotonic_folds.joblib``（list，预测时逐模型取均值）；
OOF 指标仍来自各折留出样本，不用全量数据的平均输出冒充 OOF。

``--repeats N``（默认 1，保持原行为）启用重复分层交叉：第 i 次重复用
``seed + i * 1009`` 派生种子重新划分分层折，每组拟合 folds 个 bagged 模型，
合并保存为 ``<out-dir>/isotonic_repeated.joblib``（扁平 list，预测时对全部
``repeats * folds`` 个模型取均值）。OOF 按 repeat 分别计算指标，
``metrics.json`` 记录各 repeat 结果（``oof_calibrated_repeats``）与均值/std
汇总（``oof_calibrated_summary``）；``config.json`` 记录 repeats/seeds/bagged。

``--method histogram`` 时改用等宽分箱校准（HistogramCalibrator，与等宽箱
ECE 口径对齐）：OOF 用 ``histogram_oof_probs``，最终在全部 validation 上
拟合并保存 ``<out-dir>/histogram.joblib``；``config.json`` 记录
method/n_bins/alpha。histogram 暂不支持 ``--bagged``/``--repeats>1``。
默认 ``--method isotonic`` 行为不变。

禁止在 test 预测上运行：输入文件名（主名）含 "test" 直接拒绝。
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
        "--predictions",
        required=True,
        help="validation 逐条预测 CSV（含 label,prob_positive 列）",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bagged",
        action="store_true",
        help="按与 OOF 相同的分层折拟合 folds 个模型取均值（降方差），"
        "保存 isotonic_folds.joblib；默认 full 单模型行为不变",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="重复分层交叉次数（默认 1，保持原行为）；>1 时第 i 次重复用 "
        "seed + i*1009 派生种子重新划分分层折，每组拟合 folds 个 bagged "
        "模型，合并保存 isotonic_repeated.joblib，OOF 按 repeat 记录指标",
    )
    parser.add_argument(
        "--method",
        choices=["isotonic", "histogram"],
        default="isotonic",
        help="校准方法（默认 isotonic，行为不变）；histogram 为等宽分箱校准，"
        "保存 histogram.joblib，config 记录 method/n_bins/alpha",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=15,
        help="histogram 等宽分箱数（仅 --method histogram，默认 15）",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="histogram 平滑强度（仅 --method histogram，>=0，默认 1.0）",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        print(f"--repeats 必须 >= 1，得到 {args.repeats}", file=sys.stderr)
        return 2
    if args.method == "histogram":
        if args.bagged or args.repeats > 1:
            print(
                "--method histogram 暂不支持 --bagged / --repeats>1",
                file=sys.stderr,
            )
            return 2
        if args.n_bins < 1:
            print(f"--n-bins 必须 >= 1，得到 {args.n_bins}", file=sys.stderr)
            return 2
        if not math.isfinite(args.alpha) or args.alpha < 0:
            print(f"--alpha 必须为有限非负数，得到 {args.alpha}", file=sys.stderr)
            return 2

    pred_path = Path(args.predictions)
    if "test" in pred_path.stem.lower():
        print(
            f"拒绝在疑似 test 预测上拟合校准器（文件名含 'test'）: {pred_path}",
            file=sys.stderr,
        )
        return 2
    if not pred_path.exists():
        print(f"预测文件不存在: {pred_path}", file=sys.stderr)
        return 2

    import numpy as np
    import pandas as pd

    from hotel_sentiment.calibration import (
        HistogramCalibrator,
        fit_isotonic,
        fit_isotonic_bagged,
        fit_isotonic_repeated,
        histogram_oof_probs,
        isotonic_oof_probs,
        isotonic_oof_probs_repeated,
        repeat_seed,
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

    raw_metrics = compute_metrics(labels, probs)
    seeds = [repeat_seed(args.seed, r) for r in range(args.repeats)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    repeated_metrics = None
    if args.method == "histogram":
        # 等宽分箱校准：OOF 与最终模型同口径，直接匹配等宽箱 ECE
        oof = histogram_oof_probs(
            probs,
            labels,
            n_splits=args.folds,
            seed=args.seed,
            alpha=args.alpha,
            n_bins=args.n_bins,
        )
        oof_metrics = compute_metrics(labels, oof)
        model = HistogramCalibrator(n_bins=args.n_bins, alpha=args.alpha).fit(
            probs, labels
        )
        model_path = save_isotonic(model, out_dir / "histogram.joblib")
        fit_scope = "full_validation（OOF 仅用于评估；最终模型用全部 validation 拟合）"
    elif args.repeats == 1:
        # OOF 指标始终来自各折留出样本（与 bagged 无关，不用全量平均冒充 OOF）
        oof = isotonic_oof_probs(probs, labels, n_splits=args.folds, seed=args.seed)
        oof_metrics = compute_metrics(labels, oof)
        if args.bagged:
            model = fit_isotonic_bagged(
                probs, labels, n_splits=args.folds, seed=args.seed
            )
            model_path = save_isotonic(model, out_dir / "isotonic_folds.joblib")
            fit_scope = "stratified_fold_models（bagging：每折 train split 一个模型，预测取均值）"
        else:
            model = fit_isotonic(probs, labels)  # 最终在全部 validation 上拟合
            model_path = save_isotonic(model, out_dir / "isotonic.joblib")
            fit_scope = (
                "full_validation（OOF 仅用于评估；最终模型用全部 validation 拟合）"
            )
    else:
        # 重复分层交叉：每次重复用派生种子重新划分分层折，OOF 按 repeat 分别计算
        oof_list = isotonic_oof_probs_repeated(
            probs, labels, n_splits=args.folds, seed=args.seed, repeats=args.repeats
        )
        repeated_metrics = [
            {"repeat": r, "seed": seed, **compute_metrics(labels, oof)}
            for r, (seed, oof) in enumerate(zip(seeds, oof_list, strict=True))
        ]
        summary_keys = (
            "accuracy",
            "macro_f1",
            "negative_recall",
            "positive_recall",
            "ece",
        )
        oof_summary = {
            key: {
                "mean": float(np.mean([m[key] for m in repeated_metrics])),
                "std": float(np.std([m[key] for m in repeated_metrics], ddof=1)),
            }
            for key in summary_keys
        }
        model = fit_isotonic_repeated(
            probs, labels, n_splits=args.folds, seed=args.seed, repeats=args.repeats
        )
        model_path = save_isotonic(model, out_dir / "isotonic_repeated.joblib")
        fit_scope = (
            f"repeated_stratified_fold_models（{args.repeats} 组派生种子分层折，"
            f"每组 {args.folds} 个 bagged 模型，预测取全部 "
            f"{args.repeats * args.folds} 个模型均值）"
        )

    config = {
        "method": args.method,
        "predictions_csv": str(pred_path),
        "n_samples": len(df),
        "folds": args.folds,
        "seed": args.seed,
        "repeats": args.repeats,
        "seeds": seeds,
        "bagged": bool(args.bagged),
        "fit_scope": fit_scope,
    }
    if args.method == "histogram":
        config["n_bins"] = args.n_bins
        config["alpha"] = args.alpha
    else:
        config["sklearn_params"] = {"out_of_bounds": "clip", "y_min": 0.0, "y_max": 1.0}
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")
    metrics = {
        "config": config,
        "oof_raw": raw_metrics,
    }
    if repeated_metrics is None:
        metrics["oof_calibrated"] = oof_metrics
    else:
        metrics["oof_calibrated_repeats"] = repeated_metrics
        metrics["oof_calibrated_summary"] = oof_summary
    metrics["artifacts"] = {"model": str(model_path)}
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"[oof-raw] acc={raw_metrics['accuracy']:.4f} "
        f"macro_f1={raw_metrics['macro_f1']:.4f} ece={raw_metrics['ece']:.4f}"
    )
    if repeated_metrics is None:
        print(
            f"[oof-{args.method}] acc={oof_metrics['accuracy']:.4f} "
            f"macro_f1={oof_metrics['macro_f1']:.4f} ece={oof_metrics['ece']:.4f}"
        )
    else:
        for m in repeated_metrics:
            print(
                f"[oof-isotonic r{m['repeat']} seed={m['seed']}] "
                f"acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
                f"ece={m['ece']:.4f}"
            )
        s = oof_summary
        print(
            f"[oof-isotonic mean±std over {args.repeats} repeats] "
            f"acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f} "
            f"macro_f1={s['macro_f1']['mean']:.4f}±{s['macro_f1']['std']:.4f} "
            f"ece={s['ece']['mean']:.4f}±{s['ece']['std']:.4f}"
        )
    print(f"model={model_path}")
    print("FIT ISOTONIC OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
