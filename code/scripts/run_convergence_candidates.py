"""深度优化收敛轮 runner：H_cosine20 / I_constant20（epochs20 + 早停）。

复用 run_laya_candidates 的矩阵校验/resume 辅助函数（不修改该文件），
输出 artifacts/runs/deep_optimization/convergence/{name}/，增量 manifest，
并与既有 A-G 合并排名（引用既有指标，不重训）。test 绝不运行。

用法:
    uv run python scripts/run_convergence_candidates.py [--resume] [--only H_cosine20] [--force]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_laya_candidates import (  # ty: ignore[import-not-found]
    candidate_train_config,
    is_complete,
    load_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "convergence_candidates.json"
)
DEFAULT_OUT = ROOT / "artifacts" / "runs" / "deep_optimization" / "convergence"
PRIOR_COMBINED = (
    ROOT / "artifacts" / "runs" / "laya_targeted_candidates" / "combined_ranking.json"
)


def equivalent_command(config, out_dir: Path) -> str:
    return (
        "uv run python scripts/train_laya.py"
        f" --out {out_dir} --epochs {config.epochs} --micro-batch {config.micro_batch}"
        f" --grad-accum {config.grad_accum} --head-lr {config.head_lr}"
        f" --weight-decay {config.weight_decay} --seed {config.seed}"
        f" --log-every {config.log_every} --lr-schedule {config.lr_schedule}"
        f" --early-stop-patience {config.early_stop_patience}"
        f" --early-stop-min-epochs {config.early_stop_min_epochs}"
        f" --negative-loss-weight {config.negative_loss_weight} --device cuda"
    )


def write_combined_ranking(out_root: Path, runs: list[dict], complete: bool) -> dict:
    """H/I 与既有 A-G（引用 laya_targeted_candidates/combined_ranking.json）合并。"""
    entries = []
    if PRIOR_COMBINED.is_file():
        with open(PRIOR_COMBINED, encoding="utf-8") as f:
            prior = json.load(f)
        entries.extend(
            {
                k: e[k]
                for k in (
                    "name",
                    "source",
                    "best_val_macro_f1",
                    "val_ece_15bins",
                    "best_epoch",
                    "out_dir",
                )
            }
            for e in prior["ranking"]
        )
    entries.extend(
        {
            "name": r["name"],
            "source": "deep_optimization/convergence",
            "best_val_macro_f1": r["summary"]["best_val_macro_f1"],
            "val_ece_15bins": r["summary"]["val_ece_15bins"],
            "best_epoch": r["summary"]["best_epoch"],
            "out_dir": r["out_dir"],
        }
        for r in runs
    )
    entries.sort(
        key=lambda e: (
            -float(e["best_val_macro_f1"]),
            float(e["val_ece_15bins"]),
            int(e["best_epoch"]),
        )
    )
    doc = {
        "rule": "best_val_macro_f1 降序；并列取 val ECE 更低；再并列取 best_epoch 更小",
        "note": "A-G 引用既有指标未重训；H/I 为本轮收敛候选",
        "complete_matrix": complete,
        "ranking": [{"rank": i + 1, **e} for i, e in enumerate(entries)],
        "best": entries[0]["name"] if entries else None,
    }
    with open(out_root / "combined_ranking.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return doc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from hotel_sentiment.modeling import load_agent, snapshot_dir
    from hotel_sentiment.train import load_split_csv, train_head

    matrix = load_matrix(args.config)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    train_rows = load_split_csv(Path(args.data_dir) / "train.csv")
    val_rows = load_split_csv(Path(args.data_dir) / "validation.csv")
    snap = snapshot_dir(args.cache_dir)

    manifest_path = out_root / "runner_manifest.json"
    manifest: dict[str, Any]
    if manifest_path.is_file() and args.resume:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {"config_file": str(args.config), "matrix": matrix, "runs": []}

    def write_manifest() -> None:
        manifest["completed"] = [r["name"] for r in manifest["runs"]]
        manifest["pending"] = [
            c["name"]
            for c in matrix["candidates"]
            if c["name"] not in set(manifest["completed"])
        ]
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    for candidate in matrix["candidates"]:
        name = candidate["name"]
        if args.only and name not in args.only:
            continue
        out_dir = out_root / name
        config = candidate_train_config(matrix, candidate)
        cmd = equivalent_command(config, out_dir)
        if is_complete(out_dir) and not args.force:
            print(f"[skip] {name} 产物完整", flush=True)
            with open(out_dir / "summary.json", encoding="utf-8") as f:
                summary = json.load(f)
        else:
            if out_dir.exists() and not is_complete(out_dir):
                if not (args.resume or args.force):
                    print(
                        f"[abort] {name} 存在不完整目录；用 --resume 或 --force",
                        file=sys.stderr,
                    )
                    write_manifest()
                    return 3
                print(f"[resume] 清理不完整目录 {out_dir}", flush=True)
                shutil.rmtree(out_dir)
            print(f"[run] {name}: {cmd}", flush=True)
            t0 = time.perf_counter()
            agent = load_agent(snap, device=args.device)  # 每候选独立从指定快照初始化
            summary = train_head(agent, train_rows, val_rows, config, out_dir)
            summary["train_seconds"] = round(time.perf_counter() - t0, 1)
            with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            del agent
        manifest["runs"] = [r for r in manifest["runs"] if r["name"] != name]
        manifest["runs"].append(
            {"name": name, "command": cmd, "out_dir": str(out_dir), "summary": summary}
        )
        write_manifest()
        print(
            f"[done] {name} best_val_macro_f1={summary['best_val_macro_f1']:.4f} "
            f"epoch={summary['best_epoch']}/{summary['stopped_epoch']} "
            f"({summary['stop_reason']}) ece={summary['val_ece_15bins']:.4f}",
            flush=True,
        )

    write_manifest()
    complete = len(manifest["runs"]) == len(matrix["candidates"])
    doc = write_combined_ranking(out_root, manifest["runs"], complete)
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    print("CONVERGENCE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
