"""Worker 启动与 PK 探针共用的本地封版身份口径。"""

import hashlib
import json
from pathlib import Path

RUN_ASSETS = ("head.pt", "config.json", "temperature.json")
# Laya 0.4.12 的本地快照：根模型权重、Agent 配置、编码器配置和 tokenizer。
SNAPSHOT_ASSETS = (
    "model.safetensors",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
TOKENIZER_CONFIG_KEY = "model/tokenizer/tokenizer_config.json"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_run_config(run_dir: Path) -> dict:
    return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))


def identity_assets(
    model_dir: Path, run_dir: Path, repo_root: Path, cfg: dict
) -> dict[str, Path]:
    from fusion import resolve_baseline_path, validate_fusion_config

    assets = {f"model/{rel}": model_dir / rel for rel in SNAPSHOT_ASSETS}
    assets.update({f"run/{rel}": run_dir / rel for rel in RUN_ASSETS})
    fusion = validate_fusion_config(cfg)
    if fusion is not None:
        assets["fusion/baseline"] = resolve_baseline_path(
            fusion.baseline_model, repo_root
        )
        if fusion.calibration_model is not None:
            assets["fusion/calibration"] = resolve_baseline_path(
                fusion.calibration_model, repo_root
            )
    return assets


def asset_stamps(assets: dict[str, Path]) -> dict[str, tuple[int, ...]]:
    """拒绝加载期间变化的关键资产；Laya 自身可能原子修复 tokenizer 配置。"""
    stamps = {}
    for key, path in assets.items():
        if key == TOKENIZER_CONFIG_KEY:
            continue
        stat = path.stat()
        stamps[key] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    return stamps


def build_identity(
    model_dir: Path,
    run_dir: Path,
    assets: dict[str, Path],
    cfg: dict,
    temperature: float,
    revision: str | None,
) -> dict:
    from modeling import DEFAULT_HEAD_MAX_LEN, MAX_LEN
    from predict import resolve_allow_tf32, resolve_inference_options

    option_order, threshold = resolve_inference_options(cfg)
    return {
        "schema": 1,
        "revision": revision,
        "run_revision": cfg.get("revision"),
        "model_dir": str(model_dir.resolve()),
        "run_dir": str(run_dir.resolve()),
        "config": {
            "max_len": int(cfg.get("max_len", MAX_LEN)),
            "head_max_len": int(cfg.get("head_max_len", DEFAULT_HEAD_MAX_LEN)),
            "inference_option_order": option_order,
            "decision_threshold": threshold,
            "allow_tf32": resolve_allow_tf32(cfg),
            "temperature": temperature,
            "fusion": cfg.get("fusion"),
        },
        # fusion 资产在预测时按现行流程重读；这里只记录启动时的封版快照。
        "asset_sha256": {key: sha256_file(path) for key, path in assets.items()},
    }
