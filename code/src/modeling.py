"""模型下载、加载、编码器冻结与决策头存取。

固定使用 ``convaiinnovations/laya-multilingual`` 的指定 revision；
编码器完全冻结，只训练 Laya 原生决策头（type_emb / head / scorer / act_head）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

MODEL_ID = "convaiinnovations/laya-multilingual"
REVISION = "1720e3e3357cfe1e281542e223f8273b0890ca34"
MAX_LEN = 512
DEFAULT_HEAD_MAX_LEN = 192  # checkpoint rl_agent_config.json 的默认值

POS_ANSWER = "positive"
NEG_ANSWER = "negative"
ANSWER_TO_LABEL = {POS_ANSWER: 1, NEG_ANSWER: 0}

#: 二分类情感问题：选项顺序固定为 [positive, negative]，与 target 构造一致。
SENTIMENT_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": "这条中文酒店评论表达的情感倾向是哪一种？",
    "criteria": {
        POS_ANSWER: "评论整体满意、表扬或推荐这家酒店",
        NEG_ANSWER: "评论整体不满意、批评或抱怨这家酒店",
    },
}


def snapshot_dir(cache_dir: str | Path) -> Path:
    """指定 revision 在 HF 缓存中的快照目录（不触发下载）。"""
    return (
        Path(cache_dir)
        / ("models--" + MODEL_ID.replace("/", "--"))
        / "snapshots"
        / REVISION
    )


def download_checkpoint(cache_dir: str | Path) -> Path:
    """把指定 revision 的权重下载到 cache_dir，返回本地快照目录。"""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_ID, revision=REVISION, cache_dir=str(cache_dir))
    return Path(path)


def load_agent(model_dir: str | Path, device: str | None = None):
    """从本地快照目录加载 Laya Agent（离线可用）。"""
    import laya

    agent = laya.load(str(model_dir), device=device)
    if getattr(agent, "revision", None) is None:
        name = Path(model_dir).resolve().name
        if len(name) == 40 and all(c in "0123456789abcdef" for c in name.lower()):
            agent.revision = name
    return agent


# ---------------------------------------------------------------- 编码器冻结


def freeze_encoder(model: torch.nn.Module) -> dict[str, int]:
    """冻结编码器全部参数，返回冻结/可训练参数计数。"""
    encoder = model.encoder  # type: ignore[attr-defined]
    if not isinstance(encoder, torch.nn.Module):
        raise TypeError("model.encoder 不是 nn.Module")
    for p in encoder.parameters():
        p.requires_grad_(False)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"frozen_params": frozen, "trainable_params": trainable}


def verify_encoder_frozen(model: torch.nn.Module) -> None:
    """参数检查：编码器不允许存在任何 requires_grad=True 的参数。"""
    bad = [
        n
        for n, p in model.named_parameters()
        if n.startswith("encoder.") and p.requires_grad
    ]
    if bad:
        raise RuntimeError(
            f"编码器未完全冻结，仍有可训练参数: {bad[:5]} (共 {len(bad)} 个)"
        )


def encoder_fingerprint(model: torch.nn.Module) -> str:
    """编码器全部参数的 SHA-256 指纹，作为训练前后权重未变的证据。"""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if not name.startswith("encoder."):
            continue
        t = p.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- 决策头存取

_HEAD_PREFIXES = ("encoder.",)


def head_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """决策头（全部非编码器参数与 buffer）的 CPU 副本。"""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith(_HEAD_PREFIXES)
    }


def load_head_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """把 head_state_dict 的结果写回模型；只允许缺编码器键。"""
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith(_HEAD_PREFIXES)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"决策头键不匹配: missing={bad_missing}, unexpected={unexpected}"
        )


def save_head(
    model: torch.nn.Module, config: dict[str, Any], out_dir: str | Path
) -> Path:
    """保存决策头权重与配置到 out_dir，返回目录。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(head_state_dict(model), out / "head.pt")
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return out


def load_head(model: torch.nn.Module, run_dir: str | Path) -> dict[str, Any]:
    """从 run_dir 加载决策头权重与配置。"""
    run = Path(run_dir)
    state = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
    load_head_state(model, state)
    with open(run / "config.json", encoding="utf-8") as f:
        return json.load(f)
