"""3 折交叉拟合（cross-fit）校准 runner：OOF 温度/isotonic 校准链。

流程（全部只用 train+validation，绝不触碰 test）：
1) 合并 artifacts/data/{train,validation}.csv，按 review 分组
   StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026)，
   折内 train/validation 文本 overlap 必须为 0；
2) 每折独立训练（lr5e-4/wd0.01/seed13/epochs6/mb1/ga32/512/shuffle_options/FP32）；
3) 每折 validation 用 evaluate_prompt_order 输出双顺序概率，再按
   confidence_fallback(threshold=0.9) + 原 baseline 融合得到概率；
4) 合并 OOF 预测 -> 复用 metrics 计算校准前指标 -> fit_isotonic_calibrator.py
   --bagged 拟合并输出 OOF 校准后指标；
5) 全量数据训练 final head，应用 OOF 校准器（config 记录路径）。

用法:
    uv run python scripts/run_crossfit_calibration.py [--device cuda] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
DATA_DIR = ROOT / "artifacts" / "data"
OUT_ROOT = ROOT / "artifacts" / "runs" / "crossfit"
BASELINE_MODEL = "artifacts/final/baseline/baseline_tfidf_logreg.joblib"
N_SPLITS = 3
RANDOM_STATE = 2026

#: 训练超参（与 J 系列一致）
TRAIN_ARGS = {
    "epochs": 6,
    "micro_batch": 1,
    "grad_accum": 32,
    "head_lr": 5e-4,
    "weight_decay": 0.01,
    "seed": 13,
}

#: 主代理给定的既有参照：低于/劣于此即不推荐 test
REFERENCE = {"macro_f1": 0.9089, "oof_ece": 0.0146}
RECOMMEND_TOLERANCE = {"macro_f1": 0.002, "oof_ece": 0.005}


def ensure_no_test(path: Path) -> Path:
    """所有输出路径不得含 'test'（防误触内部 test 口径）。"""
    if "test" in path.stem.lower():
        raise ValueError(f"输出路径禁止包含 'test': {path}")
    return path


def load_merged() -> pd.DataFrame:
    """合并 train+validation（id,review,label），校验总量。"""
    frames = []
    for name in ("train", "validation"):
        df = pd.read_csv(DATA_DIR / f"{name}.csv", keep_default_na=False)
        df["source_split"] = name
        frames.append(df[["id", "review", "label", "source_split"]])
    merged = pd.concat(frames, ignore_index=True)
    if len(merged) != 6990:
        raise ValueError(f"合并行数应为 6990，得到 {len(merged)}")
    if set(merged["label"].unique()) - {0, 1}:
        raise ValueError("label 只能为 0/1")
    return merged


def build_folds(merged: pd.DataFrame, out_root: Path) -> list[dict[str, Any]]:
    """按 review 分组的分层 3 折划分，写折 CSV 与 audit 到 out_root/fold_{i}/。"""
    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    folds = []
    groups = merged["review"].to_numpy()
    y = merged["label"].to_numpy()
    for i, (train_idx, val_idx) in enumerate(sgkf.split(merged, y, groups), start=1):
        tr, va = merged.iloc[train_idx], merged.iloc[val_idx]
        overlap = set(tr["review"]) & set(va["review"])
        if overlap:
            raise RuntimeError(f"fold {i} train/validation 文本 overlap={len(overlap)}")
        fold_dir = ensure_no_test(out_root / f"fold_{i}")
        fold_dir.mkdir(parents=True, exist_ok=True)
        tr_out = tr[["id", "review", "label"]].reset_index(drop=True)
        va_out = va[["id", "review", "label"]].reset_index(drop=True)
        tr_out.to_csv(fold_dir / "train.csv", index=False)
        va_out.to_csv(fold_dir / "validation.csv", index=False)
        audit = {
            "fold": i,
            "n_train": len(tr_out),
            "n_validation": len(va_out),
            "train_label_counts": tr_out["label"].value_counts().to_dict(),
            "validation_label_counts": va_out["label"].value_counts().to_dict(),
            "train_validation_text_overlap": 0,
            "n_unique_groups_train": int(tr["review"].nunique()),
            "n_unique_groups_validation": int(va["review"].nunique()),
            "source_split_counts_train": tr["source_split"].value_counts().to_dict(),
            "source_split_counts_validation": va["source_split"]
            .value_counts()
            .to_dict(),
        }
        with open(fold_dir / "audit.json", "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False, indent=2)
        folds.append({"fold": i, "data_dir": fold_dir, "audit": audit})
        print(f"[fold {i}] train={len(tr_out)} val={len(va_out)} overlap=0", flush=True)
    return folds


def run(cmd: list[str], log_path: Path) -> int:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd, check=False, stdout=log, stderr=subprocess.STDOUT, env=env
        )
    return proc.returncode


def train_fold(fold_dir: Path, head_dir: Path, device: str) -> int:
    cmd = [
        sys.executable,
        str(SCRIPTS / "train_laya.py"),
        "--data-dir",
        str(fold_dir),
        "--out",
        str(head_dir),
        "--cache-dir",
        str(ROOT / "artifacts" / "hf_cache"),
        "--epochs",
        str(TRAIN_ARGS["epochs"]),
        "--micro-batch",
        str(TRAIN_ARGS["micro_batch"]),
        "--grad-accum",
        str(TRAIN_ARGS["grad_accum"]),
        "--head-lr",
        str(TRAIN_ARGS["head_lr"]),
        "--weight-decay",
        str(TRAIN_ARGS["weight_decay"]),
        "--seed",
        str(TRAIN_ARGS["seed"]),
        "--log-every",
        "1000",
        "--shuffle-options",
        "--device",
        device,
    ]
    return run(cmd, head_dir.parent / "logs" / f"train_{head_dir.name}.log")


def fold_probabilities(head_dir: Path, fold_dir: Path, device: str) -> int:
    cmd = [
        sys.executable,
        str(SCRIPTS / "evaluate_prompt_order.py"),
        "--run-dir",
        str(head_dir),
        "--data-dir",
        str(fold_dir),
        "--out",
        str(head_dir.parent / "prompt_order"),
        "--splits",
        "validation",
        "--batch-size",
        "1",
        "--device",
        device,
    ]
    return run(cmd, head_dir.parent / "logs" / "eval_prompt_order.log")


BASELINE_KWARGS = {"ngram_range": (1, 3), "C": 4.0}  # 与最终 baseline D 配置一致
BASELINE_SEED = 42


def fit_fold_baseline(
    fold_dir: Path, out_path: Path, force: bool = False, allow_overlap: bool = False
):
    """在该折 train 上拟合 TF-IDF Logistic（baseline D 配置），绝不使用原 baseline。

    拟合范围（fold train reviews）与折 validation 必须零重叠，从源头杜绝
    baseline 泄漏；``allow_overlap=True`` 仅用于 final_head 的全量 baseline
    （其 validation 为 in-sample 存档口径），此时重叠写入 meta 而不报错。
    拟合结果保存到 out_path（fold_i/baseline.joblib）。
    """
    from hotel_sentiment.baseline import load_model, save_model
    from hotel_sentiment.baseline import train as train_baseline

    if out_path.is_file() and not force:
        return load_model(out_path)
    tr = pd.read_csv(fold_dir / "train.csv", keep_default_na=False)
    va = pd.read_csv(fold_dir / "validation.csv", keep_default_na=False)
    overlap = set(tr["review"]) & set(va["review"])
    if overlap and not allow_overlap:
        raise RuntimeError(
            f"{fold_dir} baseline 拟合范围与 validation 重叠 {len(overlap)} 条"
        )
    model = train_baseline(
        tr["review"].tolist(),
        tr["label"].astype(int).tolist(),
        seed=BASELINE_SEED,
        **BASELINE_KWARGS,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, out_path)
    meta = {
        "fit_scope": str(fold_dir / "train.csv"),
        "n_fit": len(tr),
        "fit_validation_text_overlap": len(overlap),
        "allow_overlap": bool(allow_overlap),
        "config": {"seed": BASELINE_SEED, **BASELINE_KWARGS},
        "note": (
            "折内 baseline：validation 仅用于预测，从不参与拟合"
            if not allow_overlap
            else "final 全量 baseline：validation 为 in-sample 存档口径，不作泛化结论"
        ),
    }
    with open(
        out_path.parent / f"{out_path.name}.fit_meta.json", "w", encoding="utf-8"
    ) as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return model


def fuse_fold_predictions(head_dir: Path, fold_dir: Path) -> pd.DataFrame:
    """双顺序平均概率 + confidence_fallback(0.9)+折内 baseline 融合（无泄漏）。

    baseline 一律为该折 train 上拟合的 ``baseline.joblib``（与最终 baseline
    D 配置一致 ngram(1,3)/C=4/seed42），绝不复用原 train 训练的 baseline——
    折 validation 88.88% 来自原 train，复用会造成标签泄漏。
    """
    from hotel_sentiment.fusion import (
        FUSION_METHOD_CONFIDENCE_FALLBACK,
        FusionConfig,
        baseline_prob_positive,
        fuse_probs,
    )

    csv = head_dir.parent / "prompt_order" / "validation_prompt_order_predictions.csv"
    df = pd.read_csv(csv, keep_default_na=False)
    # prompt_order 预测不含 review：从折的 validation.csv 按 id 对齐补齐
    val = pd.read_csv(fold_dir / "validation.csv", keep_default_na=False)
    if df["id"].tolist() != val["id"].tolist():
        raise RuntimeError(f"{csv} 与 {fold_dir / 'validation.csv'} 的 id 顺序不一致")
    df = df.merge(val[["id", "review"]], on="id", how="left")
    p_avg = df["prob_positive_avg"].to_numpy(np.float64)
    laya_pair = np.stack([p_avg, 1.0 - p_avg], axis=-1)
    baseline_model = fit_fold_baseline(fold_dir, head_dir.parent / "baseline.joblib")
    config = FusionConfig(
        method=FUSION_METHOD_CONFIDENCE_FALLBACK,
        laya_weight=0.9,
        baseline_weight=0.1,
        baseline_model=str(head_dir.parent / "baseline.joblib"),
        confidence_threshold=0.9,
    )
    p_base = baseline_prob_positive(baseline_model, df["review"].tolist())
    fused = fuse_probs(laya_pair, p_base, config)
    out = df[
        [
            "id",
            "label",
            "prob_positive_avg",
            "prob_positive_current",
            "prob_positive_current_reversed",
        ]
    ].copy()
    out["prob_baseline"] = np.round(p_base, 6)
    out["prob_positive"] = np.round(fused[:, 0], 6)  # fit_isotonic_calibrator 读取列
    out["prediction"] = (out["prob_positive"] >= 0.5).astype(int)
    return out


def merge_oof(fold_frames: list[pd.DataFrame], out_path: Path) -> pd.DataFrame:
    oof = pd.concat(fold_frames, ignore_index=True)
    if oof["id"].duplicated().any():
        raise RuntimeError("OOF 预测 id 重复（折划分泄漏）")
    ensure_no_test(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out_path, index=False)
    return oof


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="重跑已存在的折训练")
    parser.add_argument(
        "--redo-fusion",
        action="store_true",
        help="忽略已存在的 fused CSV，用折内 baseline 重新融合（泄漏修复用）",
    )
    args = parser.parse_args()

    out_root = OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = ensure_no_test(out_root / "crossfit_summary.json")
    summary: dict[str, Any] = {
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "train_args": TRAIN_ARGS,
        "fusion": {
            "method": "confidence_fallback",
            "confidence_threshold": 0.9,
            "baseline_model": BASELINE_MODEL,
            "laya_prob_source": "dual_order_average",
        },
        "reference": REFERENCE,
        "folds": [],
    }
    if summary_path.is_file():  # 断点续跑：保留既有训练记录
        with open(summary_path, encoding="utf-8") as f:
            summary.update(json.load(f))

    # 泄漏修复归档：旧 fused/OOF/isotonic/leakage_analysis 基于"原 train 训练的
    # baseline"产生（88.88% OOF validation 被 baseline 见过），全部标记 deprecated。
    if (
        not args.force
        and not (out_root / "crossfit_summary.deprecated_leaked.json").is_file()
    ):
        if summary_path.is_file():
            shutil.copy2(
                summary_path, out_root / "crossfit_summary.deprecated_leaked.json"
            )
        for name in ("oof_predictions.csv",):
            src = out_root / name
            if src.is_file():
                shutil.copy2(src, out_root / "oof_predictions.deprecated_leaked.csv")
        for name in ("isotonic", "leakage_analysis.json"):
            src = out_root / name
            if src.is_file():
                dst = (
                    out_root / f"{Path(name).stem}_deprecated_leaked{Path(name).suffix}"
                )
                if src.is_dir():
                    shutil.move(str(src), str(dst))
                else:
                    shutil.copy2(src, dst)
        stale_fused = list(out_root.glob("fold_*/fold_validation_fused.csv"))
        for p in stale_fused:
            shutil.move(str(p), str(p.with_suffix(".deprecated_leaked.csv")))
        print(
            "[deprecated] 旧泄漏产物已归档（*deprecated_leaked*），"
            "将用折内 baseline 重新生成融合/校准",
            flush=True,
        )

    # 1) 折划分（artifacts/data/crossfit/fold_{i}/）
    merged = load_merged()
    folds = build_folds(merged, DATA_DIR / "crossfit")
    summary["n_merged"] = len(merged)

    # 2)+3) 逐折训练 + 双顺序概率 + fusion（断点续跑：已完成产物直接复用）
    fold_frames = []
    for fold in folds:
        i = fold["fold"]
        head_dir = out_root / f"fold_{i}" / "head"
        fused_path = ensure_no_test(head_dir.parent / "fold_validation_fused.csv")
        if not (head_dir / "summary.json").is_file() or args.force:
            t0 = time.perf_counter()
            code = train_fold(fold["data_dir"], head_dir, args.device)
            summary["folds"].append(
                {
                    "fold": i,
                    "train_exit_code": code,
                    "train_seconds": round(time.perf_counter() - t0, 1),
                }
            )
            if code != 0:
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                print(f"fold {i} 训练失败（EXIT={code}），详见 logs/", file=sys.stderr)
                return code
        if fused_path.is_file() and not args.force and not args.redo_fusion:
            print(f"[skip] fold {i} fused 预测已存在", flush=True)
            fold_frames.append(pd.read_csv(fused_path, keep_default_na=False))
            continue
        po_csv_i = (
            head_dir.parent
            / "prompt_order"
            / ("validation_prompt_order_predictions.csv")
        )
        if not po_csv_i.is_file() or args.force:
            code = fold_probabilities(head_dir, fold["data_dir"], args.device)
            if code != 0:
                print(f"fold {i} 双顺序评测失败（EXIT={code}）", file=sys.stderr)
                return code
        fused = fuse_fold_predictions(head_dir, fold["data_dir"])
        fused.to_csv(fused_path, index=False)
        fold_frames.append(fused)
        print(f"[fold {i}] fusion 完成 n={len(fused)}", flush=True)

    # 4) OOF 合并 + 校准前指标 + isotonic
    oof_path = ensure_no_test(out_root / "oof_predictions.csv")
    oof = merge_oof(fold_frames, oof_path)
    from hotel_sentiment.metrics import compute_metrics

    oof_raw = compute_metrics(
        oof["label"].astype(int).tolist(), oof["prob_positive"].to_numpy()
    )
    summary["oof_raw_fused"] = {
        k: v for k, v in oof_raw.items() if not isinstance(v, dict)
    }
    iso_dir = ensure_no_test(out_root / "isotonic")
    code = run(
        [
            sys.executable,
            str(SCRIPTS / "fit_isotonic_calibrator.py"),
            "--predictions",
            str(oof_path),
            "--out-dir",
            str(iso_dir),
            "--bagged",
        ],
        out_root / "logs" / "fit_isotonic.log",
    )
    if code != 0:
        print(f"isotonic 拟合失败（EXIT={code}）", file=sys.stderr)
        return code
    with open(iso_dir / "metrics.json", encoding="utf-8") as _mf:
        iso_metrics = json.load(_mf)
    summary["oof_isotonic"] = {
        "oof_raw": iso_metrics["oof_raw"],
        "oof_calibrated": iso_metrics["oof_calibrated"],
        "model": iso_metrics["artifacts"]["model"],
    }

    # 泄漏核验 + 分量指标：baseline 为折内拟合，fit 范围与折 validation 零重叠
    from hotel_sentiment.metrics import compute_metrics as _cm

    fit_checks = []
    for fold in folds:
        meta_path = out_root / f"fold_{fold['fold']}" / "baseline.joblib.fit_meta.json"
        with open(meta_path, encoding="utf-8") as _bf:
            fit_checks.append({"fold": fold["fold"], **json.load(_bf)})
    if not all(c["fit_validation_text_overlap"] == 0 for c in fit_checks):
        raise RuntimeError("存在 baseline 拟合范围与折 validation 重叠")
    leakage = {
        "baseline_fit_scopes": fit_checks,
        "components": {
            "dual_order_avg_leakfree": _cm(
                oof["label"].astype(int).tolist(), oof["prob_positive_avg"].to_numpy()
            ),
            "fold_local_baseline": _cm(
                oof["label"].astype(int).tolist(), oof["prob_baseline"].to_numpy()
            ),
            "fused_leakfree": _cm(
                oof["label"].astype(int).tolist(), oof["prob_positive"].to_numpy()
            ),
        },
        "reference_note": (
            "参照 0.9089/ECE0.0146 在原 validation 上得到，原 baseline 从未见过原 "
            "validation，不存在同类泄漏；本 OOF 的 head/baseline 也未见过折 "
            "validation，两者口径可比。"
        ),
    }
    la_path = ensure_no_test(out_root / "leakage_analysis.json")
    with open(la_path, "w", encoding="utf-8") as f:
        json.dump(leakage, f, ensure_ascii=False, indent=2)
    summary["leakage_analysis"] = {"file": str(la_path), "all_fit_scopes_clean": True}
    summary["fusion"] = {
        "method": "confidence_fallback",
        "confidence_threshold": 0.9,
        "baseline": "per_fold_baseline.joblib（折内 train 拟合，baseline D 配置）",
        "laya_prob_source": "dual_order_average",
    }
    summary["oof_components"] = {
        "dual_order_avg_leakfree": {
            k: leakage["components"]["dual_order_avg_leakfree"][k]
            for k in ("macro_f1", "ece")
        },
        "fold_local_baseline": {
            k: leakage["components"]["fold_local_baseline"][k]
            for k in ("macro_f1", "ece")
        },
        "fused_leakfree": {
            k: leakage["components"]["fused_leakfree"][k] for k in ("macro_f1", "ece")
        },
    }

    # 5) 全量 final head + 应用 OOF 校准器
    final_dir = out_root / "final_head"
    final_data = ensure_no_test(DATA_DIR / "crossfit" / "final_data")
    if not (final_dir / "summary.json").is_file() or args.force:
        merged_csv = ensure_no_test(DATA_DIR / "crossfit" / "merged_full.csv")
        merged_csv.parent.mkdir(parents=True, exist_ok=True)
        merged[["id", "review", "label"]].to_csv(merged_csv, index=False)
        # train_laya 需要 train.csv/validation.csv：final 用 merged 作 train，
        # validation 复用原 validation（仅占位，final 评估为 in-sample 仅存档）
        final_data.mkdir(parents=True, exist_ok=True)
        merged[["id", "review", "label"]].to_csv(final_data / "train.csv", index=False)
        pd.read_csv(DATA_DIR / "validation.csv", keep_default_na=False)[
            ["id", "review", "label"]
        ].to_csv(final_data / "validation.csv", index=False)
        t0 = time.perf_counter()
        code = train_fold(final_data, final_dir, args.device)
        summary["final_train_exit_code"] = code
        summary["final_train_seconds"] = round(time.perf_counter() - t0, 1)
        if code != 0:
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            return code
    # final head 的 validation（in-sample，仅存档）+ OOF 校准器应用。
    # baseline 与折内口径一致：全量 6990 上以 baseline D 配置重拟合
    # （final validation 本身 in-sample，仅存档诊断，不作泛化结论）。
    code = fold_probabilities(final_dir, final_data, args.device)
    summary["final_eval_exit_code"] = code
    final_eval_dir = out_root / "final_head_validation_insample"
    if code == 0:
        po_csv = (
            final_dir.parent
            / "prompt_order"
            / "validation_prompt_order_predictions.csv"
        )
        po = pd.read_csv(po_csv, keep_default_na=False)
        val_reviews = pd.read_csv(final_data / "validation.csv", keep_default_na=False)
        if po["id"].tolist() != val_reviews["id"].tolist():
            raise RuntimeError("final head 评测 id 与 validation.csv 顺序不一致")
        po = po.merge(val_reviews[["id", "review"]], on="id", how="left")
        p_avg = po["prob_positive_avg"].to_numpy(np.float64)
        from hotel_sentiment.calibration import apply_isotonic, load_isotonic
        from hotel_sentiment.fusion import (
            FUSION_METHOD_CONFIDENCE_FALLBACK,
            FusionConfig,
            baseline_prob_positive,
            fuse_probs,
        )

        baseline_full = fit_fold_baseline(
            final_data,
            final_dir.parent / "baseline_full.joblib",
            force=True,
            allow_overlap=True,  # final validation 本就 in-sample，仅存档
        )
        config = FusionConfig(
            method=FUSION_METHOD_CONFIDENCE_FALLBACK,
            laya_weight=0.9,
            baseline_weight=0.1,
            baseline_model=str(final_dir.parent / "baseline_full.joblib"),
            confidence_threshold=0.9,
        )
        p_base = baseline_prob_positive(baseline_full, po["review"].tolist())
        fused = fuse_probs(np.stack([p_avg, 1 - p_avg], axis=-1), p_base, config)
        calibrator = load_isotonic(iso_dir / "isotonic_folds.joblib")
        calibrated = apply_isotonic(calibrator, fused[:, 0])
        y = po["label"].to_numpy()
        final_eval_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "id": po["id"],
                "label": y,
                "prob_positive_fused_insample": np.round(fused[:, 0], 6),
                "prob_positive_calibrated_insample": np.round(calibrated, 6),
            }
        ).to_csv(final_eval_dir / "final_validation_insample.csv", index=False)
        summary["final_head_insample_note"] = (
            "final head 与 baseline_full 都在合并数据上训练，validation 为 in-sample，"
            "仅存档不作泛化结论；泛化证据只看 OOF（各折 validation 由未见过该样本的"
            "head+baseline 产生）"
        )
        summary["final_head"] = {
            "dir": str(final_dir),
            "calibrator": str(iso_dir / "isotonic_folds.joblib"),
            "baseline_full": str(final_dir.parent / "baseline_full.joblib"),
            "fusion_config": summary["fusion"],
        }

    # 结论：与参照比较，决定是否建议 test。
    # 口径说明：参照 0.9089/ECE 0.0146 是在原 validation（baseline 从未见过的
    # 样本）上得到的，不存在本次已修复的 baseline 泄漏；本次 OOF 的 head 与
    # baseline 也都从未见过折 validation 样本，两者可比。
    oof_f1 = summary["oof_isotonic"]["oof_calibrated"]["macro_f1"]
    oof_ece = summary["oof_isotonic"]["oof_calibrated"]["ece"]
    f1_ok = oof_f1 >= REFERENCE["macro_f1"] - RECOMMEND_TOLERANCE["macro_f1"]
    ece_ok = oof_ece <= REFERENCE["oof_ece"] + RECOMMEND_TOLERANCE["oof_ece"]
    summary["recommend_final_test"] = bool(f1_ok and ece_ok)
    summary["recommend_reason"] = (
        f"OOF(calibrated, 无泄漏) MacroF1={oof_f1:.4f} vs 参照 {REFERENCE['macro_f1']}，"
        f"ECE={oof_ece:.4f} vs 参照 {REFERENCE['oof_ece']}；"
        f"f1_ok={f1_ok} ece_ok={ece_ok}。参照在原 validation 上得到（baseline 未见过），"
        "与本 OOF 口径可比，无同类泄漏。"
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "oof_raw_fused",
                    "oof_isotonic",
                    "recommend_final_test",
                    "recommend_reason",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("CROSSFIT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
