"""离线预测入口：CSV(id,review) -> CSV(id,prediction,confidence)。

用法:
    uv run python scripts/predict.py --input in.csv --output out.csv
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
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-dir", default=str(ROOT / "artifacts" / "final" / "laya"))
    parser.add_argument("--cache-dir", default=str(ROOT / "artifacts" / "hf_cache"))
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--online", action="store_true", help="允许联网（默认完全离线）"
    )
    args = parser.parse_args()

    from hotel_sentiment import predict as predict_mod

    if not args.online:
        predict_mod.enable_offline()

    from hotel_sentiment.modeling import snapshot_dir

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        print(f"本地快照不存在: {snap}；离线模式无法下载", file=sys.stderr)
        return 2
    summary = predict_mod.predict_csv(
        snap, args.run_dir, args.input, args.output, device=args.device
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("PREDICT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
