"""linear probe 入口：冻结 Laya 编码器提特征（带缓存）+ 训练小线性头。

只使用 train/validation 划分；编码器全程冻结并以指纹证明未变。特征缓存
校验模型 revision 与源 CSV 的 SHA-256，不匹配即拒绝（除非显式
--recompute-features 重新提取）。本脚本的产物与正式 predict 的
head.pt 运行目录区分，正式预测集成由后续主流程决定。

用法:
    uv run python scripts/train_feature_head.py [--epochs 30] [--recompute-features]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[2]

SPLITS = ("train", "validation")


def load_split_with_ids(csv_path: Path) -> tuple[list[str], list[str], list[int], int]:
    """读取划分 CSV，过滤空评论；返回 (ids, reviews, labels, 空评论数)。"""
    from hotel_sentiment.predict import is_empty_review, read_prediction_input

    df = read_prediction_input(csv_path, required=("id", "review", "label"))
    mask = [is_empty_review(r) for r in df["review"]]
    kept = df[[not m for m in mask]]
    return (
        kept["id"].tolist(),
        kept["review"].tolist(),
        kept["label"].astype(int).tolist(),
        int(sum(mask)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "artifacts" / "data"))
    parser.add_argument(
        "--out", default=str(ROOT / "artifacts" / "runs" / "feature_head")
    )
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument(
        "--feature-cache", default=str(ROOT / "artifacts" / "features" / "meanpool")
    )
    parser.add_argument("--recompute-features", action="store_true")
    parser.add_argument("--extract-batch-size", type=int, default=2, choices=(1, 2))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2, choices=(1, 2))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import numpy as np
    import pandas as pd
    import torch

    from hotel_sentiment import features as feat
    from hotel_sentiment.feature_head import (
        ProbeConfig,
        probe_prob_positive,
        save_probe_run,
        train_probe,
    )
    from hotel_sentiment.metrics import predict_labels
    from hotel_sentiment.modeling import (
        MAX_LEN,
        MODEL_ID,
        REVISION,
        download_checkpoint,
        encoder_fingerprint,
        freeze_encoder,
        load_agent,
        snapshot_dir,
        verify_encoder_frozen,
    )

    data_dir = Path(args.data_dir)
    split_csvs = {name: data_dir / f"{name}.csv" for name in SPLITS}
    missing = [str(p) for p in split_csvs.values() if not p.exists()]
    if missing:
        print(
            f"划分文件不存在: {missing}（先运行 scripts/prepare_data.py）",
            file=sys.stderr,
        )
        return 2

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        snap = download_checkpoint(args.cache_dir)
    agent = load_agent(snap, device=args.device)
    model, tok = agent.model, agent.tok
    device = (
        agent.device
        if isinstance(agent.device, torch.device)
        else torch.device(agent.device)
    )

    counts = freeze_encoder(model)
    verify_encoder_frozen(model)
    fp_before = encoder_fingerprint(model)
    model.to(device).eval()
    model.encoder.eval()  # 冻结编码器是固定特征提取器，关掉 dropout

    # -------------------------------------------------- 特征（缓存优先）
    caches = {}
    cache_dir = Path(args.feature_cache)
    for split, csv_path in split_csvs.items():
        ids, reviews, labels, n_empty = load_split_with_ids(csv_path)
        expected = feat.default_meta(split, csv_path, len(ids), -1)
        expected["n_empty_reviews"] = n_empty
        cache = None
        if not args.recompute_features:
            try:
                cache = feat.load_feature_cache(
                    cache_dir,
                    split,
                    expected_meta={
                        k: v
                        for k, v in expected.items()
                        if k not in ("n_samples", "feature_dim")
                    },
                )
            except FileNotFoundError:
                cache = None
            except ValueError as exc:
                print(
                    f"特征缓存无效（{exc}）；用 --recompute-features 重建",
                    file=sys.stderr,
                )
                return 2
        if cache is None:
            print(f"提取 {split} 特征: {len(ids)} 条（空评论已过滤 {n_empty} 条）")
            t0 = time.perf_counter()
            feats = feat.extract_features(
                model.encoder,
                tok,
                reviews,
                max_len=MAX_LEN,
                batch_size=args.extract_batch_size,
                device=device,
                log_every=50,
            )
            meta = feat.default_meta(split, csv_path, len(ids), feats.shape[1])
            meta["n_empty_reviews"] = n_empty
            feat.save_feature_cache(cache_dir, split, ids, labels, feats, meta)
            cache = feat.load_feature_cache(cache_dir, split)
            print(
                f"  {split}: {tuple(feats.shape)} 用时 {time.perf_counter() - t0:.1f}s"
            )
        caches[split] = cache

    fp_after = encoder_fingerprint(model)
    if fp_before != fp_after:
        raise RuntimeError("特征提取前后编码器指纹不一致，冻结失效！")

    # -------------------------------------------------- 训练 probe
    config = ProbeConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    result = train_probe(
        caches["train"].features,
        caches["train"].labels,
        caches["validation"].features,
        caches["validation"].labels,
        config,
    )

    out = Path(args.out)
    run_config = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "max_len": MAX_LEN,
        "pooling": feat.POOLING,
        "special_tokens": feat.SPECIAL_TOKENS,
        "feature_cache": str(cache_dir.resolve()),
        "param_counts": counts,
        "encoder_fingerprint": fp_before,
        "probe": "LinearProbe（单层线性，与正式 head.pt 区分）",
    }
    saved = save_probe_run(out, result, run_config, config)

    # 验证集逐条预测（校准后概率）
    val = caches["validation"]
    prob_pos = probe_prob_positive(result["model"], val.features, result["temperature"])
    preds = predict_labels(prob_pos)
    pd.DataFrame(
        {
            "id": val.ids,
            "label": val.labels,
            "prob_positive": np.round(prob_pos, 6),
            "prediction": preds,
            "confidence": np.round(np.maximum(prob_pos, 1 - prob_pos), 6),
        }
    ).to_csv(out / "validation_predictions.csv", index=False)

    summary = {
        "out_dir": str(saved["dir"]),
        "n_train": len(caches["train"].labels),
        "n_val": len(val.labels),
        "best_epoch": result["best_epoch"],
        "best_val_macro_f1": result["best_val_macro_f1"],
        "calibrated_val_metrics": result["val_metrics"],
        "temperature": result["temperature"],
        "encoder_fingerprint": fp_before,
        "param_counts": counts,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("FEATURE HEAD TRAIN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
