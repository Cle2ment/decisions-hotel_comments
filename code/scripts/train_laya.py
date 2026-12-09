"""训练入口：冻结编码器，训练二分类决策头，验证集选优 + 温度校准。

默认读取 artifacts/data/{train,validation}.csv（id,review,label）。
划分尚未生成时用 --smoke 从 vendor 原始数据抽少量样本冒烟，
样本写到运行目录下，不写 core lane 的 artifacts/data。

用法:
    uv run python scripts/train_laya.py [--smoke] [--epochs 3] [--micro-batch 1]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]
VENDOR_CSV = (
    ROOT
    / "vendor"
    / "ChineseNlpCorpus"
    / "datasets"
    / "ChnSentiCorp_htl_all"
    / "ChnSentiCorp_htl_all.csv"
)


def make_smoke_split(
    out_dir: Path, n_train: int, n_val: int, seed: int
) -> tuple[Path, Path]:
    """从 vendor 原始 CSV 分层抽样，生成冒烟用 train/validation 划分。"""
    import pandas as pd

    df = pd.read_csv(VENDOR_CSV)
    df = df.dropna(subset=["review"])
    df = df[df["review"].str.strip().str.len() > 0]
    df = df.reset_index().rename(columns={"index": "id"})
    parts = []
    for label, n in (
        (1, (n_train + n_val) // 2),
        (0, (n_train + n_val) - (n_train + n_val) // 2),
    ):
        parts.append(df[df["label"] == label].sample(n=n, random_state=seed))
    sample = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train, val = sample.iloc[:n_train], sample.iloc[n_train:]
    data_dir = out_dir / "smoke_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train[["id", "review", "label"]].to_csv(data_dir / "train.csv", index=False)
    val[["id", "review", "label"]].to_csv(data_dir / "validation.csv", index=False)
    return data_dir / "train.csv", data_dir / "validation.csv"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "runs" / "repro"))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument(
        "--smoke", action="store_true", help="划分不存在时用少量原始样本冒烟"
    )
    parser.add_argument("--smoke-train", type=int, default=64)
    parser.add_argument("--smoke-val", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--negative-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--lr-schedule", default="cosine", choices=["cosine", "constant"]
    )
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-epochs", type=int, default=10)
    parser.add_argument(
        "--shuffle-options",
        action="store_true",
        help="训练期每 epoch 随机 current/reversed 选项顺序（验证仍用 current）",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from hotel_sentiment.modeling import download_checkpoint, load_agent, snapshot_dir
    from hotel_sentiment.train import TrainConfig, load_split_csv, train_head

    data_dir = Path(args.data_dir)
    train_csv, val_csv = data_dir / "train.csv", data_dir / "validation.csv"
    if not (train_csv.exists() and val_csv.exists()):
        if not args.smoke:
            print(
                f"划分文件不存在: {train_csv} / {val_csv}；加 --smoke 用少量原始样本冒烟",
                file=sys.stderr,
            )
            return 2
        train_csv, val_csv = make_smoke_split(
            Path(args.out), args.smoke_train, args.smoke_val, seed=13
        )
        print(
            f"smoke 划分: {train_csv} ({args.smoke_train}) / {val_csv} ({args.smoke_val})"
        )

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        snap = download_checkpoint(args.cache_dir)
    agent = load_agent(snap, device=args.device)

    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        log_every=args.log_every,
        negative_loss_weight=args.negative_loss_weight,
        lr_schedule=args.lr_schedule,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_epochs=args.early_stop_min_epochs,
        shuffle_options=args.shuffle_options,
    )
    summary = train_head(
        agent, load_split_csv(train_csv), load_split_csv(val_csv), config, args.out
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("TRAIN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
