"""选项顺序（位置偏置）诊断评测：同一决策头在 normal/reversed 问题下对 validation 前向。

加载已保存的最终决策头与温度（与 evaluate_laya.py 同一套产物），在 validation
上以 current / current_reversed（可选 concise）问题分别前向，报告各变体的
Macro-F1 / ECE / 两类召回率、逐条概率、预测翻转率、概率偏移，以及仅作诊断的
两顺序概率平均结果。只用于测量中文二分类选项位置偏置，不产生任何正式口径。

用法:
    uv run python scripts/evaluate_prompt_order.py [--device cuda] [--batch-size 2]

默认完全离线、只评测 validation 并输出到 artifacts/runs/deep_optimization/prompt_order/；
test（含教师 Test_Set）一律拒绝：位置偏置诊断不得触碰测试集。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]


def _reject_test_splits(splits: list[str]) -> list[str]:
    """返回被拒绝的 split 名：任何名字里含 test 的划分都不得用于本诊断。"""
    return [s for s in splits if "test" in s.lower()]


def evaluate_variant(
    agent,
    reviews: list[str],
    labels: list[int],
    question: dict[str, Any],
    temperature: float,
    max_len: int,
    head_max_len: int,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    """对非空评论子集前向，返回 (校准后 prob_positive, 前向秒数)。

    target 由 build_question_items 按选项 key 映射（推理时只用其结构，
    不影响前向）；概率列按 positive 的 key 位置取出，不硬编码槽位。
    """
    from hotel_sentiment.calibration import apply_temperature
    from hotel_sentiment.prompting import (
        build_question_items,
        option_probs_to_prob_positive,
    )
    from hotel_sentiment.train import compute_logits

    items, valid, skipped = build_question_items(
        agent.tok,
        reviews,
        labels,
        question,
        max_len=max_len,
        head_max_len=head_max_len,
    )
    if skipped["empty_text"] or skipped["invalid"] or len(items) != len(reviews):
        raise ValueError(
            f"存在无法编码的评论（{skipped}），输入 {len(reviews)} 条仅 "
            f"{len(items)} 条可用；空评论应在上游回退中剔除"
        )
    if [v["index"] for v in valid] != list(range(len(reviews))):
        raise RuntimeError("valid 映射与输入顺序不一致")

    t0 = time.perf_counter()
    logits = compute_logits(
        agent.model,
        agent.tok,
        items,
        agent.device,
        max_len,
        head_max_len,
        batch_size=batch_size,
    )
    if agent.device.type == "cuda":
        import torch

        torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - t0
    probs = apply_temperature(logits, temperature)
    return option_probs_to_prob_positive(probs, question), forward_seconds


def evaluate_split(
    agent,
    run_config: dict,
    temperature: float,
    split_csv: str | Path,
    split_name: str,
    variants: list[str],
    batch_size: int,
    out_dir: Path,
) -> dict[str, Any]:
    """评测一个划分（只允许 validation 类划分，test 在上游被拒绝）。"""
    from hotel_sentiment import prompting
    from hotel_sentiment.metrics import compute_metrics, predict_labels
    from hotel_sentiment.predict import (
        FALLBACK_PROB_POSITIVE,
        fallback_mask,
        read_prediction_input,
    )

    df = read_prediction_input(split_csv, required=("id", "review", "label"))
    reviews = df["review"].tolist()
    labels = df["label"].astype(int).tolist()
    mask = fallback_mask(reviews)
    nonempty_idx = np.nonzero(~mask)[0]

    max_len = run_config["max_len"]
    head_max_len = run_config["head_max_len"]
    prob_pos: dict[str, np.ndarray] = {}
    forward_seconds: dict[str, float] = {}
    for name in variants:
        p = np.full(len(reviews), FALLBACK_PROB_POSITIVE, dtype=np.float64)
        if nonempty_idx.size:
            pv, secs = evaluate_variant(
                agent,
                [reviews[i] for i in nonempty_idx],
                [labels[i] for i in nonempty_idx],
                prompting.QUESTIONS[name],
                temperature,
                max_len,
                head_max_len,
                batch_size,
            )
            p[nonempty_idx] = pv
            forward_seconds[name] = round(secs, 3)
        prob_pos[name] = p

    metrics_by_variant = {
        name: compute_metrics(labels, prob_pos[name]) for name in variants
    }

    comparison: dict[str, Any] = {}
    if "current" in prob_pos and "current_reversed" in prob_pos:
        cur, rev = prob_pos["current"], prob_pos["current_reversed"]
        avg = prompting.average_prob_orders(cur, rev)
        comparison = {
            "flip_and_shift": prompting.compare_prob_orders(cur, rev),
            "averaged_prob_diagnostic": {
                **compute_metrics(labels, avg),
                "note": "两顺序概率平均仅为诊断口径，不代表任何正式预测",
            },
        }

    # 逐条明细
    rows: dict[str, Any] = {"id": df["id"], "label": labels}
    for name in variants:
        rows[f"prob_positive_{name}"] = np.round(prob_pos[name], 6)
        rows[f"prediction_{name}"] = predict_labels(prob_pos[name])
    if comparison:
        cur, rev = prob_pos["current"], prob_pos["current_reversed"]
        rows["prob_positive_avg"] = np.round((cur + rev) / 2.0, 6)
        rows["prediction_flipped"] = (
            predict_labels(cur) != predict_labels(rev)
        ).astype(int)
        rows["abs_prob_shift"] = np.round(np.abs(rev - cur), 6)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{split_name}_prompt_order_predictions.csv"
    pd.DataFrame(rows).to_csv(pred_path, index=False)

    result = {
        "split": split_name,
        "variants": metrics_by_variant,
        "comparison": comparison,
        "metadata": {
            "split_csv": str(split_csv),
            "run_dir": str(run_config.get("run_dir", "")),
            "model_id": run_config.get("model_id"),
            "revision": run_config.get("revision"),
            "calibration": f"temperature_scaling_on_validation (T={temperature:.6f})",
            "max_len": max_len,
            "head_max_len": head_max_len,
            "batch_size": batch_size,
            "questions": {name: prompting.QUESTIONS[name] for name in variants},
            "n_samples": len(reviews),
            "empty_review_fallback_count": int(mask.sum()),
            "forward_seconds": forward_seconds,
            "device": str(agent.device),
            "python": platform.python_version(),
            "scope": "位置偏置诊断，仅 validation；概率平均仅为诊断口径",
            "predictions_csv": str(pred_path),
        },
    }
    with open(
        out_dir / f"{split_name}_prompt_order_metrics.json", "w", encoding="utf-8"
    ) as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument("--run-dir", default=str(ROOT / "artifacts" / "final" / "laya"))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "runs" / "deep_optimization" / "prompt_order"),
    )
    parser.add_argument("--splits", nargs="+", default=["validation"])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["current", "current_reversed"],
        choices=["current", "concise", "current_reversed"],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        choices=(1, 2),
        help="课程约束：批大小只允许 1 或 2",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--online", action="store_true", help="允许联网（默认完全离线）"
    )
    args = parser.parse_args()

    rejected = _reject_test_splits(args.splits)
    if rejected:
        print(
            f"拒绝评测 test 类划分 {rejected}：位置偏置诊断只允许 validation 等"
            "非测试划分",
            file=sys.stderr,
        )
        return 2
    if args.batch_size < 1:
        print("batch-size 必须 >= 1", file=sys.stderr)
        return 2

    from hotel_sentiment import predict as predict_mod

    if not args.online:
        predict_mod.enable_offline()

    from hotel_sentiment.modeling import snapshot_dir

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        print(f"本地快照不存在: {snap}；离线模式无法下载", file=sys.stderr)
        return 2
    out_dir = Path(args.out)

    agent, run_config, temperature, load_seconds = predict_mod.load_run(
        snap, args.run_dir, device=args.device
    )
    run_config["run_dir"] = args.run_dir
    print(
        f"loaded device={agent.device} load_seconds={load_seconds:.2f} "
        f"T={temperature:.6f} variants={args.variants}"
    )

    for split in args.splits:
        split_csv = Path(args.data_dir) / f"{split}.csv"
        result = evaluate_split(
            agent,
            run_config,
            temperature,
            split_csv,
            split,
            args.variants,
            args.batch_size,
            out_dir,
        )
        for name, m in result["variants"].items():
            print(
                f"[{split}/{name}] n={m['n_samples']} acc={m['accuracy']:.4f} "
                f"macro_f1={m['macro_f1']:.4f} neg_recall={m['negative_recall']:.4f} "
                f"pos_recall={m['positive_recall']:.4f} ece={m['ece']:.4f}"
            )
        comp = result["comparison"]
        if comp:
            fs = comp["flip_and_shift"]
            print(
                f"[{split}] flip_rate={fs['flip_rate']:.4f} "
                f"({fs['n_flipped']}/{fs['n']} 翻转: ->pos {fs['n_flipped_to_positive']}, "
                f"->neg {fs['n_flipped_to_negative']}) "
                f"mean|shift|={fs['mean_abs_prob_shift']:.4f} "
                f"max|shift|={fs['max_abs_prob_shift']:.4f}"
            )
            avg = comp["averaged_prob_diagnostic"]
            print(
                f"[{split}/averaged-diagnostic] macro_f1={avg['macro_f1']:.4f} "
                f"ece={avg['ece']:.4f}（仅诊断）"
            )
    print("PROMPT ORDER EVALUATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
