"""试点二：用学习型门控替代固定 0.9 置信度回退，只在 validation 上评估。

两个训练口径：
- ``within_val``：在 validation 内部做分层 5 折交叉拟合，估计门控本身的 OOF 收益；
- ``crossfit``：用 ``artifacts/runs/crossfit/oof_predictions.csv`` 的 train 折外
  预测训练门控，再在 validation 上评估（更接近最终部署的数据量）。

固定门控（当前正式口径）始终作为对照；不使用 test，不训练编码器。
用法（在 code/ 下执行）::

    uv run python scripts/evaluate_gate.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]

import predict as predict_mod
from calibration import (
    direction_oof_probs,
    load_temperature,
)
from fusion import (
    baseline_prob_positive,
    load_fused_baseline,
)
from metrics import (
    accuracy,
    expected_calibration_error,
    macro_f1,
    per_class_recall,
    predict_labels,
)
from modeling import (
    DEFAULT_HEAD_MAX_LEN,
    MAX_LEN,
    load_agent,
    load_head,
    snapshot_dir,
)

RUN_DIR = ROOT / "artifacts/final/laya"
CONTRAST_TOKENS = ("但是", "但", "不过", "然而", "却")
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(q / (1.0 - q))


def _features(reviews: list[str], p_laya: np.ndarray, p_base: np.ndarray) -> np.ndarray:
    text = [str(r) for r in reviews]
    conf = np.maximum(p_laya, 1.0 - p_laya)
    log_len = np.log1p(np.array([len(r) for r in text], dtype=np.float64))
    contrast = np.array(
        [float(any(tok in r for tok in CONTRAST_TOKENS)) for r in text],
        dtype=np.float64,
    )
    agree = np.abs(p_laya - p_base)
    return np.column_stack(
        [_logit(p_laya), _logit(p_base), conf, log_len, contrast, agree]
    )


def _make_gate() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=2026),
    )


def _metrics(labels: np.ndarray, prob: np.ndarray, n_bins: int = 15) -> dict:
    pred = predict_labels(prob)
    recalls = per_class_recall(labels, pred)
    return {
        "n_samples": int(labels.size),
        "accuracy": accuracy(labels, pred),
        "macro_f1": macro_f1(labels, pred),
        "negative_recall": recalls["negative_recall"],
        "positive_recall": recalls["positive_recall"],
        "ece_raw": expected_calibration_error(labels, prob, n_bins=n_bins),
        "ece_direction_oof": expected_calibration_error(
            labels,
            direction_oof_probs(prob, labels, n_splits=5, seed=42),
            n_bins=n_bins,
        ),
        "n_errors": int(np.sum(pred != labels)),
    }


def _bootstrap_delta(
    labels: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray, rounds: int
) -> dict[str, float]:
    rng = np.random.default_rng(2026)
    pred_ref = predict_labels(p_ref)
    pred_new = predict_labels(p_new)
    deltas = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        idx = rng.integers(0, labels.size, labels.size)
        y = labels[idx]
        deltas[i] = macro_f1(y, pred_new[idx]) - macro_f1(y, pred_ref[idx])
    return {
        "rounds": rounds,
        "mean": float(deltas.mean()),
        "p05": float(np.percentile(deltas, 5)),
        "p50": float(np.percentile(deltas, 50)),
        "p95": float(np.percentile(deltas, 95)),
        "p_improve": float((deltas > 0).mean()),
    }


def _mcnemar(labels: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray) -> dict:
    ref_ok = predict_labels(p_ref) == labels
    new_ok = predict_labels(p_new) == labels
    b = int(np.sum(~ref_ok & new_ok))
    c = int(np.sum(ref_ok & ~new_ok))
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        p_value = min(1.0, 2 * tail)
    return {"ref_wrong_new_right": b, "ref_right_new_wrong": c, "p_value": p_value}


def _read_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validation", default=str(ROOT / "artifacts/data/validation.csv")
    )
    parser.add_argument("--run-dir", default=str(RUN_DIR))
    parser.add_argument(
        "--crossfit-oof",
        default=str(ROOT / "artifacts/runs/crossfit/oof_predictions.csv"),
    )
    parser.add_argument("--train-csv", default=str(ROOT / "artifacts/data/train.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts/pilots"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config = _read_config(run_dir / "config.json")
    max_len = int(config.get("max_len", MAX_LEN))
    head_max_len = int(config.get("head_max_len", DEFAULT_HEAD_MAX_LEN))
    fusion = load_fused_baseline(config, ROOT)
    if fusion is None:
        raise SystemExit("final/laya/config.json 缺少 fusion 配置")

    frame = pd.read_csv(args.validation, keep_default_na=False, encoding="utf-8-sig")
    reviews = frame["review"].fillna("").astype(str).tolist()
    labels = frame["label"].to_numpy(dtype=int)

    snapshot = snapshot_dir(ROOT / "artifacts/hf_cache")
    agent = load_agent(snapshot, device=args.device)
    load_head(agent.model, run_dir)
    agent.model.eval()
    temperature = load_temperature(run_dir / "temperature.json")
    probs = predict_mod._forward_average_option_order_probs(
        agent, reviews, temperature, max_len, head_max_len, batch_size=1
    )
    p_laya = probs[:, 0]
    p_base = baseline_prob_positive(fusion.pipeline, reviews)

    # 当前正式口径：Laya 置信度 < 0.9 时整条采用 baseline 概率。
    fixed = np.where(np.maximum(p_laya, 1 - p_laya) < 0.9, p_base, p_laya)
    fusion_cfg = fusion.config
    if fusion_cfg.confidence_threshold is None:
        raise SystemExit("fusion 配置缺少 confidence_threshold")
    gate_threshold = fusion_cfg.confidence_threshold

    x_val = _features(reviews, p_laya, p_base)

    # within_val：分层 5 折交叉拟合，门控 OOF 概率。
    oof_within = np.empty_like(p_laya)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, held_idx in skf.split(x_val, labels):
        gate = _make_gate().fit(x_val[train_idx], labels[train_idx])
        oof_within[held_idx] = gate.predict_proba(x_val[held_idx])[:, 1]

    # crossfit：用 train 折外预测训练门控，再在 validation 上评估。
    oof = pd.read_csv(args.crossfit_oof, encoding="utf-8-sig")
    train_csv = pd.read_csv(args.train_csv, keep_default_na=False, encoding="utf-8-sig")
    train_text = dict(zip(train_csv["id"], train_csv["review"].astype(str)))
    train_rows = oof[oof["id"].str.startswith("train-")].copy()
    missing = [i for i in train_rows["id"] if i not in train_text]
    if missing:
        raise SystemExit(f"crossfit OOF 有 {len(missing)} 条 train id 缺评论文本")
    x_cross = _features(
        [train_text[i] for i in train_rows["id"]],
        train_rows["prob_positive_avg"].to_numpy(),
        train_rows["prob_baseline"].to_numpy(),
    )
    gate_cross = _make_gate().fit(x_cross, train_rows["label"].to_numpy(dtype=int))
    p_cross = gate_cross.predict_proba(x_val)[:, 1]

    result = {
        "data": str(args.validation),
        "run_dir": str(run_dir),
        "fixed_gate_threshold": gate_threshold,
        "laya_only": _metrics(labels, p_laya),
        "baseline_only": _metrics(labels, p_base),
        "fixed_gate": _metrics(labels, fixed),
        "learned_within_val": _metrics(labels, oof_within),
        "learned_crossfit_train": _metrics(labels, p_cross),
        "delta_within_val": _bootstrap_delta(labels, fixed, oof_within, args.bootstrap),
        "delta_crossfit_train": _bootstrap_delta(
            labels, fixed, p_cross, args.bootstrap
        ),
        "mcnemar_within_val": _mcnemar(labels, fixed, oof_within),
        "mcnemar_crossfit_train": _mcnemar(labels, fixed, p_cross),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "id": frame["id"],
            "label": labels,
            "p_laya": p_laya,
            "p_base": p_base,
            "p_fixed": fixed,
            "p_gate_within": oof_within,
            "p_gate_crossfit": p_cross,
        }
    ).to_csv(out_dir / "gate_validation_probs.csv", index=False)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("GATE PILOT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
