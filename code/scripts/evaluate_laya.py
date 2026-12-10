"""评测入口：对已保存的最终决策头统一评测指定划分。

用法:
    uv run python scripts/evaluate_laya.py [--splits validation test] [--device cuda]
默认完全离线，只评测 validation，并输出到 artifacts/runs/repro/evaluation/，
避免覆盖 artifacts/final/laya 的冻结评测或意外重跑 test。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument("--run-dir", default=str(ROOT / "artifacts" / "final" / "laya"))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "runs" / "repro" / "evaluation"),
        help="默认 artifacts/runs/repro/evaluation，避免覆盖冻结产物",
    )
    parser.add_argument("--splits", nargs="+", default=["validation"])
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--bf16", action="store_true", help="用 CUDA autocast BF16 前向做对照"
    )
    parser.add_argument(
        "--online", action="store_true", help="允许联网（默认完全离线）"
    )
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="关闭预热（默认开启；预热时间计入 load_seconds，不计入逐样本耗时）",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="启用 TF32（默认 FP32 highest；run config allow_tf32=true 同效）",
    )
    args = parser.parse_args()

    from hotel_sentiment import predict as predict_mod

    if not args.online:
        predict_mod.enable_offline()

    from hotel_sentiment.evaluate import evaluate_split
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
    if args.tf32 or predict_mod.resolve_allow_tf32(run_config):
        predict_mod.enable_tf32()
    if args.warmup:
        # 预热计入 load_seconds，不计入任何逐样本耗时
        load_seconds += predict_mod.warmup_agent(agent, run_config, temperature)
    print(
        f"loaded device={agent.device} load_seconds={load_seconds:.2f} T={temperature:.6f}"
    )

    for split in args.splits:
        split_csv = Path(args.data_dir) / f"{split}.csv"
        metrics = evaluate_split(
            agent,
            run_config,
            temperature,
            load_seconds,
            split_csv,
            out_dir,
            split,
            bf16=args.bf16,
            repo_root=ROOT,
        )
        m = metrics
        print(
            f"[{split}] n={m['n_samples']} acc={m['accuracy']:.4f} "
            f"macro_f1={m['macro_f1']:.4f} neg_recall={m['negative_recall']:.4f} "
            f"pos_recall={m['positive_recall']:.4f} ece={m['ece']:.4f} "
            f"lat_mean={m['latency']['mean_ms']:.1f}ms"
        )
        print(
            json.dumps(
                {k: v for k, v in m.items() if k != "metadata"}, ensure_ascii=False
            )
        )
    print("EVALUATE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
