"""Pass2 最终定向候选 runner（最后一次超参搜索，E/F/G）。

最小复用 run_laya_candidates 的矩阵校验 / --resume / 增量 manifest 逻辑，
仅替换默认配置与输出目录，并额外生成合并总排名（引用原 A-D 指标，不重训）。

用法:
    uv run python scripts/run_laya_targeted_candidates.py [--resume] [--only E_extended] [--force]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_laya_candidates as base_runner  # ty: ignore[import-not-found]

ROOT = Path(__file__).resolve().parents[2]
TARGETED_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "laya_targeted_candidates.json"
)
TARGETED_OUT = ROOT / "artifacts" / "runs" / "laya_targeted_candidates"
ORIGINAL_MANIFEST = (
    ROOT / "artifacts" / "runs" / "laya_candidates" / "runner_manifest.json"
)


def write_combined_ranking(out_root: Path) -> dict:
    """原始 A-D（引用既有 summary，不重训）+ 新 E-G 的总排名。"""
    with open(ORIGINAL_MANIFEST, encoding="utf-8") as f:
        original = json.load(f)
    with open(out_root / "runner_manifest.json", encoding="utf-8") as f:
        targeted = json.load(f)
    entries = [
        {
            "name": r["name"],
            "source": "laya_candidates（原 4 候选，未重训）",
            "best_val_macro_f1": r["summary"]["best_val_macro_f1"],
            "val_ece_15bins": r["summary"]["val_ece_15bins"],
            "best_epoch": r["summary"]["best_epoch"],
            "out_dir": r["out_dir"],
        }
        for r in original["runs"]
    ] + [
        {
            "name": r["name"],
            "source": "laya_targeted_candidates",
            "best_val_macro_f1": r["summary"]["best_val_macro_f1"],
            "val_ece_15bins": r["summary"]["val_ece_15bins"],
            "best_epoch": r["summary"]["best_epoch"],
            "out_dir": r["out_dir"],
        }
        for r in targeted["runs"]
    ]
    entries.sort(
        key=lambda e: (
            -float(e["best_val_macro_f1"]),
            float(e["val_ece_15bins"]),
            int(e["best_epoch"]),
        )
    )
    doc = {
        "rule": "best_val_macro_f1 降序；并列取 val ECE 更低；再并列取 best_epoch 更小",
        "note": "A-D 引用原 runner_manifest 指标，未重新训练；E-G 为最后一轮定向候选",
        "complete": len(targeted["runs"]) == len(targeted["matrix"]["candidates"]),
        "ranking": [{"rank": i + 1, **e} for i, e in enumerate(entries)],
        "best": entries[0]["name"] if entries else None,
    }
    with open(out_root / "combined_ranking.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return doc


def main() -> int:
    argv = sys.argv[1:]
    sys.argv = [
        sys.argv[0],
        "--config",
        str(TARGETED_CONFIG),
        "--out-root",
        str(TARGETED_OUT),
        *argv,
    ]
    code = base_runner.main()
    if code == 0:
        doc = write_combined_ranking(TARGETED_OUT)
        print(json.dumps(doc, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
