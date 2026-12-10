"""试点一：三个已训决策头（同编码器、不同 seed）的概率集成，只在 validation 上评估。

用法（在 code/ 下执行）::

    uv run python scripts/evaluate_ensemble.py

只读取本地快照与已保存的 head/temperature，不训练、不访问 test。
输出 JSON 与逐条概率到 artifacts/pilots/（本地产物，不入 Git）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]

import predict as predict_mod  # noqa: E402
from calibration import load_temperature  # noqa: E402
from fusion import (  # noqa: E402
    baseline_prob_positive,
    fuse_probs,
    load_fused_baseline,
)
from metrics import (  # noqa: E402
    accuracy,
    expected_calibration_error,
    macro_f1,
    per_class_recall,
    predict_labels,
)
from modeling import (  # noqa: E402
    DEFAULT_HEAD_MAX_LEN,
    MAX_LEN,
    load_agent,
    load_head,
    snapshot_dir,
)

DEFAULT_SINGLE = ROOT / "artifacts/final/laya"
DEFAULT_RUNS = [
    ROOT / "artifacts/runs/deep_optimization/rotation/J_rotation6",
    ROOT / "artifacts/runs/deep_optimization/rotation/J_seed21",
    ROOT / "artifacts/runs/deep_optimization/rotation/J_seed42",
]


def _read_config(run_dir: Path) -> dict:
    with open(run_dir / "config.json", encoding="utf-8") as f:
        return json.load(f)


def _head_probs(
    agent,
    reviews: list[str],
    run_dir: Path,
    max_len: int,
    head_max_len: int,
) -> np.ndarray:
    """加载指定 run 的决策头，返回双顺序平均后的 (N,2) [pos, neg] 概率。"""
    temperature = load_temperature(run_dir / "temperature.json")
    load_head(agent.model, run_dir)
    agent.model.eval()
    return predict_mod._forward_average_option_order_probs(
        agent,
        reviews,
        temperature,
        max_len,
        head_max_len,
        batch_size=1,
    )


def _binary_metrics(
    labels: np.ndarray, probs: np.ndarray, n_bins: int = 15
) -> dict[str, float | int | None]:
    p = probs[:, 0]
    pred = predict_labels(p)
    recalls = per_class_recall(labels, pred)
    return {
        "n_samples": int(labels.size),
        "accuracy": accuracy(labels, pred),
        "macro_f1": macro_f1(labels, pred),
        "negative_recall": recalls["negative_recall"],
        "positive_recall": recalls["positive_recall"],
        "ece": expected_calibration_error(labels, p, n_bins=n_bins),
        "n_errors": int(np.sum(pred != labels)),
    }


def _bootstrap_delta(
    labels: np.ndarray,
    p_single: np.ndarray,
    p_ensemble: np.ndarray,
    rounds: int,
    seed: int = 2026,
) -> dict[str, float]:
    """配对 bootstrap：同一重采样上计算 Macro-F1 差（集成 - 单头）。"""
    rng = np.random.default_rng(seed)
    pred_single = predict_labels(p_single)
    pred_ensemble = predict_labels(p_ensemble)
    deltas = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        idx = rng.integers(0, labels.size, labels.size)
        y = labels[idx]
        deltas[i] = macro_f1(y, pred_ensemble[idx]) - macro_f1(y, pred_single[idx])
    return {
        "rounds": rounds,
        "mean": float(deltas.mean()),
        "p05": float(np.percentile(deltas, 5)),
        "p50": float(np.percentile(deltas, 50)),
        "p95": float(np.percentile(deltas, 95)),
        "p_improve": float((deltas > 0).mean()),
    }


def _mcnemar(labels: np.ndarray, p_single: np.ndarray, p_ensemble: np.ndarray) -> dict:
    single_ok = predict_labels(p_single) == labels
    ensemble_ok = predict_labels(p_ensemble) == labels
    b = int(np.sum(~single_ok & ensemble_ok))
    c = int(np.sum(single_ok & ~ensemble_ok))
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        p_value = min(1.0, 2 * tail)
    return {
        "single_wrong_ensemble_right": b,
        "single_right_ensemble_wrong": c,
        "p_value": p_value,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "artifacts/data/validation.csv"))
    parser.add_argument("--single", default=str(DEFAULT_SINGLE))
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[str(p) for p in DEFAULT_RUNS],
        help="参与概率平均的 run 目录（各自带 head.pt 与 temperature.json）",
    )
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts/pilots"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    frame = pd.read_csv(args.data, keep_default_na=False, encoding="utf-8-sig")
    reviews = frame["review"].fillna("").astype(str).tolist()
    labels = frame["label"].to_numpy(dtype=int)

    single_dir = Path(args.single)
    run_dirs = [Path(p) for p in args.runs]
    run_config = _read_config(single_dir)
    max_len = int(run_config.get("max_len", MAX_LEN))
    head_max_len = int(run_config.get("head_max_len", DEFAULT_HEAD_MAX_LEN))

    snapshot = snapshot_dir(ROOT / "artifacts/hf_cache")
    if not snapshot.exists():
        raise SystemExit(f"本地快照不存在: {snapshot}")
    agent = load_agent(snapshot, device=args.device)

    fused = load_fused_baseline(run_config, ROOT)
    if fused is None:
        raise SystemExit("final/laya/config.json 缺少 fusion 配置，无法与正式口径对齐")
    prob_baseline = baseline_prob_positive(fused.pipeline, reviews)

    per_head: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    for run_dir in run_dirs:
        t0 = time.perf_counter()
        probs = _head_probs(agent, reviews, run_dir, max_len, head_max_len)
        timings[run_dir.name] = time.perf_counter() - t0
        per_head[run_dir.name] = probs[:, 0]

    ensemble_p = np.mean(np.stack(list(per_head.values()), axis=0), axis=0)
    single_p = _head_probs(agent, reviews, single_dir, max_len, head_max_len)[:, 0]

    single_fused = fuse_probs(
        np.column_stack([single_p, 1 - single_p]),
        prob_baseline,
        fused.config,
        fused.calibrator,
    )
    ensemble_fused = fuse_probs(
        np.column_stack([ensemble_p, 1 - ensemble_p]),
        prob_baseline,
        fused.config,
        fused.calibrator,
    )

    result = {
        "data": str(args.data),
        "single_run": str(single_dir),
        "ensemble_runs": [str(p) for p in run_dirs],
        "fusion": "final/laya/config.json（confidence_fallback + direction_isotonic）",
        "single": _binary_metrics(labels, single_fused),
        "ensemble": _binary_metrics(labels, ensemble_fused),
        "per_head_macro_f1": {
            name: macro_f1(labels, predict_labels(p)) for name, p in per_head.items()
        },
        "delta_macro_f1": macro_f1(labels, predict_labels(ensemble_fused[:, 0]))
        - macro_f1(labels, predict_labels(single_fused[:, 0])),
        "bootstrap": _bootstrap_delta(
            labels, single_fused[:, 0], ensemble_fused[:, 0], args.bootstrap
        ),
        "mcnemar": _mcnemar(labels, single_fused[:, 0], ensemble_fused[:, 0]),
        "forward_seconds_per_head": timings,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ensemble_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "id": frame["id"],
            "label": labels,
            "prob_single": single_p,
            "prob_ensemble": ensemble_p,
            "prob_baseline": prob_baseline,
            "review": reviews,
        }
    ).to_csv(out_dir / "validation_probs.csv", index=False)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("ENSEMBLE PILOT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
