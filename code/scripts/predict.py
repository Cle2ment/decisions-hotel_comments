"""离线预测入口：CSV(id,review) -> 提交格式 CSV(id,pred_label,confidence,latency_ms) + meta.json。

用法:
    uv run python scripts/predict.py --topic 1 --input in.csv --output out.csv \
        --batch_size 1 --device cuda
默认 HF_HUB_OFFLINE=1，仅使用本地快照与 artifacts/final/laya 产物。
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
    parser.add_argument("--topic", type=int, default=1, choices=[1])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        dest="batch_size",
        type=int,
        default=1,
        choices=[1, 2],
    )
    parser.add_argument(
        "--model",
        default=None,
        help="显式本地快照目录；默认由 --cache-dir 解析固定 revision 快照",
    )
    parser.add_argument("--run-dir", default=str(ROOT / "artifacts" / "final" / "laya"))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--online", action="store_true", help="允许联网（默认完全离线）"
    )
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="关闭预热（默认开启；预热时间计入 model_load_sec）",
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

    if args.model:
        snap = Path(args.model)
    else:
        from hotel_sentiment.modeling import snapshot_dir

        snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        print(f"本地快照不存在: {snap}；离线模式无法下载", file=sys.stderr)
        return 2
    summary = predict_mod.predict_csv(
        snap,
        args.run_dir,
        args.input,
        args.output,
        device=args.device,
        topic=args.topic,
        batch_size=args.batch_size,
        warmup=args.warmup,
        tf32=args.tf32,
        repo_root=ROOT,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("PREDICT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
