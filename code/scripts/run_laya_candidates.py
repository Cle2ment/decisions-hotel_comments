"""Pass2 候选矩阵 runner：顺序训练 configs/laya_candidates.json 中的决策头候选。

每个候选独立重新加载 checkpoint（保证相同原生决策头初始化），
输出到 artifacts/runs/laya_candidates/{name}/（不触碰 pass1），
并在根目录写 runner_manifest.json（矩阵 + 等价命令 + 各候选 summary）与 ranking.json。

用法:
    uv run python scripts/run_laya_candidates.py [--only A_lr5e-5_wd0.01 ...] [--force]
    uv run python scripts/run_laya_candidates.py --resume   # 断点续跑：完整产物跳过，不完整目录清理重跑

每完成一个候选即增量写 runner_manifest.json（含 completed/pending），
进程中断后用 --resume 从首个未完成候选继续；不做 mid-epoch 恢复。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "laya_candidates.json"
)

#: 课程固定约束，候选配置不得偏离
FIXED = {"max_len": 512, "micro_batch": 1, "grad_accum": 32, "seed": 13, "amp": False}

#: 候选目录视为“完成”所需的完整产物
COMPLETE_FILES = (
    "summary.json",
    "head.pt",
    "temperature.json",
    "config.json",
    "history.json",
)


def is_complete(out_dir: Path) -> bool:
    """候选目录是否包含全部完整产物（缺一即视为未完成，不算数）。"""
    return all((out_dir / name).is_file() for name in COMPLETE_FILES)


def load_matrix(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        matrix = json.load(f)
    base = matrix["base"]
    for key, want in FIXED.items():
        got = base.get(key)
        if got != want:
            raise ValueError(f"候选矩阵违反固定约束: {key}={got!r}，要求 {want!r}")
    names = [c["name"] for c in matrix["candidates"]]
    if len(names) != len(set(names)):
        raise ValueError(f"候选名称重复: {names}")
    return matrix


def candidate_train_config(matrix: dict, candidate: dict):
    from hotel_sentiment.train import TrainConfig

    merged = {**matrix["base"], **{k: v for k, v in candidate.items() if k != "name"}}
    config = TrainConfig(**merged)
    config.validate()
    return config


def equivalent_command(candidate: dict, config, out_dir: Path) -> str:
    cmd = (
        "uv run python scripts/train_laya.py"
        f" --out {out_dir} --epochs {config.epochs} --micro-batch {config.micro_batch}"
        f" --grad-accum {config.grad_accum} --head-lr {config.head_lr}"
        f" --weight-decay {config.weight_decay} --seed {config.seed}"
        f" --log-every {config.log_every} --device cuda"
    )
    if config.negative_loss_weight != 1.0:
        cmd += f" --negative-loss-weight {config.negative_loss_weight}"
    return cmd


def rank_key(entry: dict) -> tuple:
    """best_val_macro_f1 降序；并列时 val ECE 升序，再并列时 best_epoch 升序。"""
    s = entry["summary"]
    return (-s["best_val_macro_f1"], s["val_ece_15bins"], s["best_epoch"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument(
        "--out-root", default=str(ROOT / "artifacts" / "runs" / "laya_candidates")
    )
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument("--only", nargs="*", default=None, help="只运行指定候选名")
    parser.add_argument("--force", action="store_true", help="忽略已有 summary 重跑")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="断点续跑：完整产物齐全的候选跳过；残留的不完整目录清理后重跑",
    )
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

    manifest = {
        "config_file": str(args.config),
        "matrix": matrix,
        "data_dir": args.data_dir,
        "note": "每候选独立 load_agent，保证相同原生决策头初始化；仅用 train/validation",
        "runs": [],
    }
    manifest_path = out_root / "runner_manifest.json"

    def write_manifest() -> None:
        """每完成一个候选就落盘，进程被停止时 manifest 仍反映真实边界。"""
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
        summary_path = out_dir / "summary.json"
        config = candidate_train_config(matrix, candidate)
        cmd = equivalent_command(candidate, config, out_dir)
        if is_complete(out_dir) and not args.force:
            print(f"[skip] {name} 产物完整（--force 重跑）", flush=True)
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
        else:
            if out_dir.exists() and not is_complete(out_dir):
                if not args.resume and not args.force:
                    print(
                        f"[abort] {name} 存在不完整目录 {out_dir}；"
                        "用 --resume 清理续跑或 --force 重跑",
                        file=sys.stderr,
                    )
                    write_manifest()
                    return 3
                print(f"[resume] 清理不完整目录 {out_dir}", flush=True)
                shutil.rmtree(out_dir)
            print(f"[run] {name}: {cmd}", flush=True)
            t0 = time.perf_counter()
            agent = load_agent(snap, device=args.device)  # 每候选独立重载
            summary = train_head(agent, train_rows, val_rows, config, out_dir)
            summary["train_seconds"] = round(time.perf_counter() - t0, 1)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            del agent  # 释放显存，避免候选间累积
        manifest["runs"] = [r for r in manifest["runs"] if r["name"] != name]
        manifest["runs"].append(
            {"name": name, "command": cmd, "out_dir": str(out_dir), "summary": summary}
        )
        write_manifest()
        print(
            f"[done] {name} best_val_macro_f1={summary['best_val_macro_f1']:.4f} "
            f"epoch={summary['best_epoch']} ece={summary['val_ece_15bins']:.4f}",
            flush=True,
        )

    write_manifest()

    ranking = sorted(manifest["runs"], key=rank_key)
    ranking_doc = {
        "rule": "best_val_macro_f1 降序；并列取 val ECE 更低；再并列取 best_epoch 更小",
        "complete_matrix": len(manifest["runs"]) == len(matrix["candidates"]),
        "ranking": [
            {
                "rank": i + 1,
                "name": r["name"],
                "best_val_macro_f1": r["summary"]["best_val_macro_f1"],
                "val_ece_15bins": r["summary"]["val_ece_15bins"],
                "best_epoch": r["summary"]["best_epoch"],
                "out_dir": r["out_dir"],
            }
            for i, r in enumerate(ranking)
        ],
        "best": ranking[0]["name"] if ranking else None,
    }
    with open(out_root / "ranking.json", "w", encoding="utf-8") as f:
        json.dump(ranking_doc, f, ensure_ascii=False, indent=2)
    print(json.dumps(ranking_doc, ensure_ascii=False, indent=2))
    print("CANDIDATES OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
