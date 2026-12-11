"""final 模型 120 条离线推理分层 profiling（只计时不改预测逻辑）。

用法（在 code/ 下）:
    uv run python scripts/profile_prediction_latency.py \
        [--input ../artifacts/pk_dry_run/stress_input_120.csv] \
        [--run-dir ../artifacts/final/laya] \
        [--output ../artifacts/decision_pipeline/latency_profile.json]

口径（与生产 ``predict.predict_csv`` batch=1 的调用序列逐一对齐）：
- run-dir 默认 artifacts/final/laya，快照由 ``modeling.snapshot_dir`` 解析；
  device=cuda；FP32 highest（run config ``allow_tf32=true`` 时直接报错）；
- ``inference_option_order`` 必须为 average_current_reversed 且必须存在
  fusion，否则报错退出（profiling 只针对当前生产路径）；
- 每条非空评论依次计时：
  1. ``item_build_current_ms`` / ``item_build_reversed_ms``：
     ``prompting.build_question_items`` 两个顺序的 item 构建
     （encode_state + make_item，CPU）；
  2. ``forward_merged_ms``：``train.compute_logits`` 合并 batch=2 一次前向
     （段内含 compute_logits 内部 encode_item/collate，GPU sync 后停表）；
  3. ``baseline_ms``：``fusion.baseline_prob_positive``（CPU）；
  4. ``fuse_ms``：``fusion.fuse_probs``（含融合后校准，CPU）；
  5. ``row_total_ms``：整行耗时（行首 sync 起表 → 末次 sync 后停表）。
  每段计时前 ``torch.cuda.synchronize``，GPU 段结束 sync 后再停表；
  两顺序概率换算/平均（生产内联步骤，微秒级）计入 row_total，单列于
  unattributed 开销。
- 预热复用生产 ``predict.warmup_agent``（按 run config 模式预热一次），
  模型加载与预热时间单列，不计入任何样本耗时；
- 校验：``predict.predict_csv`` 对同输入重新预测（临时目录输出，用后即删），
  逐行对照 pred_label（必须完全一致）与概率（容差 2e-6，提交输出
  confidence 四舍五入 6 位）。

输出 JSON：每段 mean/median/p95、逐行总计、baseline 均值是否 >0.5ms、
encode 均值是否值得评估 state_ids 复用、总吞吐与单条均值。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = ROOT / "artifacts" / "pk_dry_run" / "stress_input_120.csv"
DEFAULT_RUN_DIR = ROOT / "artifacts" / "final" / "laya"
DEFAULT_CACHE_DIR = ROOT / "artifacts" / "hf_cache"
DEFAULT_OUTPUT = ROOT / "artifacts" / "decision_pipeline" / "latency_profile.json"

#: 分段计时键（顺序即生产调用顺序）。
SEGMENT_KEYS = (
    "item_build_current_ms",
    "item_build_reversed_ms",
    "forward_merged_ms",
    "baseline_ms",
    "fuse_ms",
    "row_total_ms",
)

#: 参与分段时间合计的键（row_total_ms 单独作为整行口径）。
SEGMENT_PART_KEYS = SEGMENT_KEYS[:-1]

#: 概率/置信度对照容差：提交输出 confidence 四舍五入到 6 位小数。
PROB_TOLERANCE = 2e-6

#: encode（两顺序 item 构建合计）均值达到该毫秒数时认为值得评估
#: state_ids 复用（复用可省去其中一次 encode_state 编码的量级）。
ENCODE_REUSE_CRITERIA_MS = 1.0


def summarize(values_ms: list[float]) -> dict[str, float | int]:
    """一段耗时的 n / mean / median / p95（numpy.percentile 线性插值）。"""
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="final 模型 120 条离线推理分层 profiling（不改预测逻辑）"
    )
    parser.add_argument(
        "--input", default=str(DEFAULT_INPUT), help="输入 CSV(id,review)"
    )
    parser.add_argument("--run-dir", dest="run_dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--cache-dir", dest="cache_dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT), help="profiling JSON 路径"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import fusion
    import metrics
    import predict as predict_mod
    import prompting
    import submission_io
    import train as train_mod
    from modeling import DEFAULT_HEAD_MAX_LEN, MAX_LEN, snapshot_dir

    predict_mod.enable_offline()

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        print(f"本地快照不存在: {snap}；离线模式无法下载", file=sys.stderr)
        return 2
    for label, path in (("--input", args.input), ("--run-dir", args.run_dir)):
        if not Path(path).exists():
            print(f"{label} 路径不存在: {path}", file=sys.stderr)
            return 2

    # ---- 加载（模型加载单列） ------------------------------------------------
    agent, run_config, temperature, load_seconds = predict_mod.load_run(
        snap, args.run_dir, device=args.device
    )
    option_order, threshold = predict_mod.resolve_inference_options(run_config)
    if option_order != predict_mod.OPTION_ORDER_AVERAGE_CURRENT_REVERSED:
        print(
            f"run config inference_option_order={option_order!r}，本 profiling "
            "只针对 average_current_reversed + fusion 生产路径",
            file=sys.stderr,
        )
        return 2
    if predict_mod.resolve_allow_tf32(run_config):
        print("run config allow_tf32=true，与 FP32 profiling 口径冲突", file=sys.stderr)
        return 2
    t_prep = time.perf_counter()
    fusion_obj = fusion.load_fused_baseline(run_config, repo_root=ROOT)
    fusion_load_sec = time.perf_counter() - t_prep
    if fusion_obj is None:
        print("run config 无 fusion 字段，与预期生产路径不符", file=sys.stderr)
        return 2
    warmup_seconds = predict_mod.warmup_agent(agent, run_config, temperature)

    max_len = int(run_config.get("max_len", MAX_LEN))
    head_max_len = int(run_config.get("head_max_len", DEFAULT_HEAD_MAX_LEN))
    is_cuda = getattr(agent.device, "type", None) == "cuda"

    # ---- 输入 ---------------------------------------------------------------
    df = predict_mod.read_prediction_input(args.input)
    ids = df["id"].astype(str).tolist()
    reviews = df["review"].tolist()
    empty = predict_mod.fallback_mask(reviews)
    if empty.any():
        print(
            f"输入含 {int(empty.sum())} 条空/纯空白评论；本 profiling 口径要求全部非空",
            file=sys.stderr,
        )
        return 2

    # ---- 逐行分段 profiling --------------------------------------------------
    def profile_row(review: str) -> tuple[dict[str, float], float]:
        """单行分段计时；调用序列与生产 batch=1 双顺序 + fusion 路径一致。"""

        def sync() -> None:
            if is_cuda:
                torch.cuda.synchronize()

        sync()  # 行首排空异步队列，避免上一行的 GPU 工作串入计时
        t_row = time.perf_counter()
        seg: dict[str, float] = {}
        items_by_order: list[list[dict]] = []
        for name, question in (
            ("item_build_current_ms", prompting.QUESTION_CURRENT),
            ("item_build_reversed_ms", prompting.QUESTION_CURRENT_REVERSED),
        ):
            t_seg = time.perf_counter()
            items, _valid, skipped = prompting.build_question_items(
                agent.tok, [review], [1], question, max_len, head_max_len
            )
            seg[name] = (time.perf_counter() - t_seg) * 1000
            if len(items) != 1:
                raise ValueError(f"评论无法编码（skipped={skipped}）")
            items_by_order.append(items)
        # 合并 [cur, rev] 交错后 batch=2 一次前向（生产同款交错方式）
        merged = [
            item for pair in zip(items_by_order[0], items_by_order[1]) for item in pair
        ]
        sync()
        t_seg = time.perf_counter()
        logits = train_mod.compute_logits(
            agent.model,
            agent.tok,
            merged,
            agent.device,
            max_len,
            head_max_len,
            batch_size=2,
        )
        sync()  # GPU 段结束必须同步，确保测到的是完成而非异步 launch
        seg["forward_merged_ms"] = (time.perf_counter() - t_seg) * 1000
        laya_probs = predict_mod.average_option_order_probs(
            predict_mod._probs_pos_neg(
                logits[0::2], temperature, prompting.QUESTION_CURRENT
            ),
            predict_mod._probs_pos_neg(
                logits[1::2], temperature, prompting.QUESTION_CURRENT_REVERSED
            ),
        )
        t_seg = time.perf_counter()
        prob_base = fusion.baseline_prob_positive(fusion_obj.pipeline, [review])
        seg["baseline_ms"] = (time.perf_counter() - t_seg) * 1000
        t_seg = time.perf_counter()
        fused = fusion.fuse_probs(
            laya_probs, prob_base, fusion_obj.config, calibrator=fusion_obj.calibrator
        )
        seg["fuse_ms"] = (time.perf_counter() - t_seg) * 1000
        sync()
        seg["row_total_ms"] = (time.perf_counter() - t_row) * 1000
        return seg, float(fused[0, 0])

    seg_values: dict[str, list[float]] = {key: [] for key in SEGMENT_KEYS}
    per_row: list[dict] = []
    probs_pos: list[float] = []
    t_loop = time.perf_counter()
    for rid, review in zip(ids, reviews):
        seg, prob_pos = profile_row(review)
        for key in SEGMENT_KEYS:
            seg_values[key].append(seg[key])
        probs_pos.append(prob_pos)
        per_row.append(
            {
                "id": rid,
                **{key: round(seg[key], 4) for key in SEGMENT_KEYS},
                "prob_positive": round(prob_pos, 6),
            }
        )
    loop_seconds = time.perf_counter() - t_loop

    probs_pos_arr = np.asarray(probs_pos, dtype=np.float64)
    preds = metrics.predict_labels(probs_pos_arr, threshold)
    for row, pred in zip(per_row, preds):
        row["pred_label"] = int(pred)

    # 释放本进程模型，再交给 predict_csv 独立加载做对照（避免显存双份）；
    # 置 None 而非 del：profile_row 闭包仍持有该引用，del 会使闭包名字失效
    agent = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- 校验：现有 predict_csv 同输入对照 -----------------------------------
    verify_dir = Path(tempfile.mkdtemp(prefix="latency_profile_verify_"))
    try:
        summary = predict_mod.predict_csv(
            snap,
            args.run_dir,
            args.input,
            verify_dir / "verify.csv",
            device=args.device,
            topic=1,
            batch_size=1,
            warmup=True,
            tf32=False,
            repo_root=ROOT,
        )
        ref = submission_io.read_submission(verify_dir / "verify.csv")
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)

    ref_ids = ref["id"].astype(str).tolist()
    if ref_ids != ids:
        print("校验输出 id 顺序与输入不一致", file=sys.stderr)
        return 1
    ref_labels = pd.to_numeric(ref["pred_label"], errors="raise").to_numpy(dtype=int)
    ref_probs = submission_io.prob_positive_from_pred_conf(
        ref_labels, pd.to_numeric(ref["confidence"], errors="raise").to_numpy(float)
    )
    label_mismatch = [
        {"id": ids[i], "profiled": int(preds[i]), "predict_csv": int(ref_labels[i])}
        for i in range(len(ids))
        if int(preds[i]) != int(ref_labels[i])
    ]
    prob_max_diff = float(np.max(np.abs(probs_pos_arr - ref_probs)))
    verification = {
        "method": (
            "predict.predict_csv 同输入 batch=1 对照（临时目录输出，用后即删）；"
            "pred_label 逐行必须一致，概率经 prob_positive_from_pred_conf 还原对照"
        ),
        "rows_compared": len(ids),
        "n_label_mismatch": len(label_mismatch),
        "label_mismatch_rows": label_mismatch,
        "prob_tolerance": PROB_TOLERANCE,
        "max_abs_prob_diff": prob_max_diff,
        "predict_csv_avg_inference_ms": summary["meta_content"]["avg_inference_ms"],
        "pass": len(label_mismatch) == 0 and prob_max_diff <= PROB_TOLERANCE,
    }

    # ---- 汇总 ---------------------------------------------------------------
    row_totals = np.asarray(seg_values["row_total_ms"], dtype=np.float64)
    seg_sum = np.zeros(len(ids), dtype=np.float64)
    for key in SEGMENT_PART_KEYS:
        seg_sum += np.asarray(seg_values[key], dtype=np.float64)
    encode_current = np.asarray(seg_values["item_build_current_ms"], dtype=np.float64)
    encode_reversed = np.asarray(seg_values["item_build_reversed_ms"], dtype=np.float64)
    encode_mean = float((encode_current + encode_reversed).mean())
    baseline_mean = float(
        np.asarray(seg_values["baseline_ms"], dtype=np.float64).mean()
    )
    row_mean = float(row_totals.mean())
    total_row_sec = float(row_totals.sum()) / 1000.0
    findings = {
        "baseline_mean_ms": round(baseline_mean, 4),
        "baseline_mean_gt_0_5ms": baseline_mean > 0.5,
        "encode_mean_ms": round(encode_mean, 4),
        "encode_mean_current_ms": round(float(encode_current.mean()), 4),
        "encode_mean_reversed_ms": round(float(encode_reversed.mean()), 4),
        "encode_share_of_row_mean": round(encode_mean / row_mean, 4),
        "encode_worth_state_ids_reuse": encode_mean >= ENCODE_REUSE_CRITERIA_MS,
        "encode_worth_state_ids_reuse_criterion": (
            f"两顺序 item 构建合计均值 >= {ENCODE_REUSE_CRITERIA_MS} ms"
            "（复用 state_ids 可省去其中一次 encode_state 编码的量级）"
        ),
        "forward_mean_ms": round(
            float(np.asarray(seg_values["forward_merged_ms"], dtype=np.float64).mean()),
            4,
        ),
        "mean_row_total_ms": round(row_mean, 4),
        "rows_per_sec": round(len(ids) / total_row_sec, 4),
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "script": "code/scripts/profile_prediction_latency.py",
        "purpose": "final 模型 120 条离线推理分层 profiling（不改预测逻辑）",
        "input": {
            "path": str(Path(args.input).resolve()),
            "rows": len(ids),
            "empty_fallback_rows": 0,
        },
        "model": {
            "snapshot": str(snap),
            "run_dir": str(Path(args.run_dir).resolve()),
            "device": args.device,
            "precision": "fp32 highest（未启用 TF32）",
            "inference_option_order": option_order,
            "decision_threshold": threshold,
            "fusion": fusion.fusion_metadata(fusion_obj.config),
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "load_and_warmup": {
            "model_load_sec": round(load_seconds, 4),
            "fusion_load_sec": round(fusion_load_sec, 4),
            "warmup_sec": round(warmup_seconds, 4),
            "note": (
                "预热复用生产 predict.warmup_agent 预热一次（run config 模式），"
                "模型加载与预热均不计入样本耗时"
            ),
        },
        "latency_segments_ms": {
            key: summarize(seg_values[key]) for key in SEGMENT_KEYS
        },
        "row_overhead": {
            "segments_sum_mean_ms": round(float(seg_sum.mean()), 4),
            "unattributed_mean_ms": round(float(row_totals.mean() - seg_sum.mean()), 4),
            "note": (
                "unattributed = row_total 与分段合计之差（两顺序概率换算/平均、"
                "merged 交错构建与 sync 开销）"
            ),
        },
        "throughput": {
            "rows": len(ids),
            "total_row_time_sec": round(total_row_sec, 4),
            "wall_profile_loop_sec": round(loop_seconds, 4),
            "mean_row_total_ms": round(row_mean, 4),
            "rows_per_sec": round(len(ids) / total_row_sec, 4),
        },
        "findings": findings,
        "verification": verification,
        "per_row": per_row,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        json.dumps(
            {"findings": findings, "verification": verification},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"PROFILE OK -> {out_path}")
    if not verification["pass"]:
        print("校验未通过：见 verification 字段", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
