"""冒烟：环境检查 -> 指定 revision 下载 -> 加载 -> 单条中文评论前向。

用法:
    uv run python scripts/smoke_model.py [--cache-dir ../artifacts/hf_cache] [--device cuda]
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SMOKE_REVIEW = "房间很干净，前台服务态度好，早餐也不错，下次还会住这家酒店。"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parents[2] / "artifacts" / "hf_cache"),
    )
    parser.add_argument("--device", default=None, help="cuda / cpu，默认自动")
    args = parser.parse_args()

    import laya
    import torch

    from hotel_sentiment.modeling import (
        MAX_LEN,
        REVISION,
        download_checkpoint,
        encoder_fingerprint,
        freeze_encoder,
        load_agent,
        snapshot_dir,
        verify_encoder_frozen,
    )
    from hotel_sentiment.predict import predict_reviews

    print(f"python    {platform.python_version()} ({sys.executable})")
    print(
        f"torch     {torch.__version__}, cuda_available={torch.cuda.is_available()}",
        end="",
    )
    if torch.cuda.is_available():
        print(f", gpu={torch.cuda.get_device_name(0)}")
    else:
        print()
    print(f"laya      {laya.__version__}")
    assert platform.python_version().startswith("3.13"), "要求 Python 3.13"
    assert laya.__version__ == "0.4.12", "要求 laya==0.4.12"

    snap = snapshot_dir(args.cache_dir)
    if not snap.exists():
        t0 = time.perf_counter()
        snap = download_checkpoint(args.cache_dir)
        print(f"downloaded {snap} in {time.perf_counter() - t0:.1f}s")
    else:
        print(f"cached    {snap}")
    assert snap.name == REVISION, f"快照 revision 不符: {snap.name}"

    t0 = time.perf_counter()
    agent = load_agent(snap, device=args.device)
    print(
        f"loaded    device={agent.device} in {time.perf_counter() - t0:.1f}s, revision={agent.revision}"
    )

    counts = freeze_encoder(agent.model)
    verify_encoder_frozen(agent.model)
    print(
        f"params    frozen={counts['frozen_params']:,} trainable={counts['trainable_params']:,}"
    )
    print(f"encoder fingerprint {encoder_fingerprint(agent.model)[:16]}...")

    t0 = time.perf_counter()
    logits_items = predict_reviews(
        agent,
        [SMOKE_REVIEW],
        temperature=1.0,
        head_max_len=agent.cfg.get("head_max_len", 192),
        max_len=MAX_LEN,
    )
    if agent.device.type == "cuda":
        torch.cuda.synchronize()
    preds, confs = logits_items
    print(f"forward   {time.perf_counter() - t0:.2f}s  review={SMOKE_REVIEW!r}")
    print(
        f"result    prediction={preds[0]} (1=正向) confidence={confs[0]:.4f} (未校准, T=1)"
    )
    assert preds[0] == 1, "正向冒烟评论应预测为正向"
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
