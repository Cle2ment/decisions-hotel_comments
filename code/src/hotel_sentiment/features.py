"""冻结编码器的 mean-pooling 特征提取与缓存（linear probe 准备）。

口径（显式固定，与模型输出一致）：
- tokenizer 调用固定 ``add_special_tokens=False``、``truncation=True``、
  ``max_length=max_len``，与 ``laya.train.encode_state`` 的原生状态编码一致：
  不额外加入 BOS/EOS，序列只含评论文本 token；
- pooling 为 ``last_hidden_state`` 在 ``attention_mask`` 上的均值：padding
  不参与，参与平均的 token 与编码器自身注意力可见的 token 完全相同；
- 特征按 float32 保存；批内按最长序列 padding（masked mean 对 padding
  不变，批大小不影响结果）。

缓存格式：``{cache_dir}/{split}.npz``（features/labels/ids 三个数组）+
``{cache_dir}/{split}.meta.json``（模型 revision、数据 hash 等）。加载时
校验完整性与期望元数据，不完整或不匹配直接抛错，不静默使用。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .modeling import MAX_LEN, MODEL_ID, REVISION

POOLING = "masked_mean_last_hidden_state"
SPECIAL_TOKENS = "add_special_tokens=False"
CACHE_ARRAY_KEYS = ("features", "labels", "ids")
META_REQUIRED_KEYS = (
    "model_id",
    "revision",
    "max_len",
    "pooling",
    "special_tokens",
    "split",
    "n_samples",
    "feature_dim",
    "source_csv",
    "source_sha256",
)


def sha256_file(path: str | Path) -> str:
    """流式计算文件 SHA-256（与 data.write_splits 的源数据口径一致）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def masked_mean_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """对 last_hidden_state 按 attention_mask 做均值池化，返回 (B, D)。

    任一行的有效 token 数为 0（空文本）时抛错，不产生 NaN 特征。
    """
    if last_hidden_state.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError(
            f"形状错误: hidden {tuple(last_hidden_state.shape)} vs "
            f"mask {tuple(attention_mask.shape)}"
        )
    if last_hidden_state.shape[:2] != attention_mask.shape:
        raise ValueError(
            f"hidden 与 mask 批次/序列维不一致: "
            f"{tuple(last_hidden_state.shape)} vs {tuple(attention_mask.shape)}"
        )
    mask = attention_mask.to(last_hidden_state.dtype).unsqueeze(-1)  # (B, T, 1)
    counts = mask.sum(dim=1)  # (B, 1)
    if bool((counts == 0).any()):
        raise ValueError("存在 attention_mask 全 0 的样本（空文本），无法池化")
    return (last_hidden_state * mask).sum(dim=1) / counts


@torch.no_grad()
def extract_features(
    encoder: torch.nn.Module,
    tokenizer,
    texts: list[str],
    max_len: int = MAX_LEN,
    batch_size: int = 2,
    device: torch.device | str | None = None,
    log_every: int = 0,
) -> torch.Tensor:
    """对文本列表提取 masked mean 特征，返回 CPU float32 张量 (N, D)。

    encoder 需处于 eval 模式（本函数不改其状态）；空文本（token 数为 0）
    抛 ValueError，由调用方先行过滤。device 为 None 时沿用 encoder 参数
    所在设备。
    """
    if not texts:
        raise ValueError("texts 为空")
    if batch_size < 1:
        raise ValueError(f"batch_size 必须为正，得到 {batch_size}")
    if device is None:
        device = next(encoder.parameters()).device
    device = torch.device(device)
    pad_id = int(tokenizer.pad_token_id)

    id_lists: list[list[int]] = []
    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_len,
        )
        ids = list(encoded["input_ids"])
        if not ids:
            raise ValueError(f"文本 token 数为 0（空文本）: {text[:50]!r}")
        id_lists.append(ids)

    out: list[torch.Tensor] = []
    for start in range(0, len(id_lists), batch_size):
        chunk = id_lists[start : start + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, ids in enumerate(chunk):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, : len(ids)] = 1
        hidden = encoder(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
        ).last_hidden_state
        out.append(masked_mean_pool(hidden.float(), attention_mask.to(device)).cpu())
        if log_every and (start // batch_size + 1) % log_every == 0:
            done = min(start + batch_size, len(id_lists))
            print(f"特征提取 {done}/{len(id_lists)}", flush=True)
    return torch.cat(out, dim=0).to(torch.float32)


@dataclass(frozen=True)
class FeatureCache:
    """一次加载的划分特征：ids/labels/features 与元数据。"""

    ids: np.ndarray  # (N,) str
    labels: np.ndarray  # (N,) int64
    features: torch.Tensor  # (N, D) float32
    meta: dict[str, Any]


def default_meta(
    split: str, source_csv: str | Path, n_samples: int, feature_dim: int
) -> dict[str, Any]:
    """构造缓存元数据；revision 固定为 modeling.REVISION。"""
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "max_len": MAX_LEN,
        "pooling": POOLING,
        "special_tokens": SPECIAL_TOKENS,
        "split": split,
        "n_samples": int(n_samples),
        "feature_dim": int(feature_dim),
        "source_csv": str(source_csv),
        "source_sha256": sha256_file(source_csv),
    }


def _cache_paths(cache_dir: str | Path, split: str) -> tuple[Path, Path]:
    d = Path(cache_dir)
    return d / f"{split}.npz", d / f"{split}.meta.json"


def save_feature_cache(
    cache_dir: str | Path,
    split: str,
    ids,
    labels,
    features: torch.Tensor,
    meta: dict[str, Any],
) -> dict[str, Path]:
    """保存一个划分的特征缓存；写前做长度一致性校验。"""
    ids_arr = np.asarray(ids, dtype=str)
    labels_arr = np.asarray(labels, dtype=np.int64)
    feats = features.detach().cpu().to(torch.float32)
    n = feats.shape[0]
    if feats.ndim != 2 or ids_arr.shape != (n,) or labels_arr.shape != (n,):
        raise ValueError(
            f"长度不一致: features {tuple(feats.shape)}, "
            f"labels {labels_arr.shape}, ids {ids_arr.shape}"
        )
    bad = set(np.unique(labels_arr).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"labels 只能为 0/1，发现: {sorted(bad)}")
    if meta.get("n_samples") != n or meta.get("feature_dim") != feats.shape[1]:
        raise ValueError("meta 的 n_samples/feature_dim 与数组不一致")

    npz_path, meta_path = _cache_paths(cache_dir, split)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, features=feats.numpy(), labels=labels_arr, ids=ids_arr)
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"npz": npz_path, "meta": meta_path}


def load_feature_cache(
    cache_dir: str | Path,
    split: str,
    expected_meta: dict[str, Any] | None = None,
) -> FeatureCache:
    """加载并校验特征缓存；不完整或与 expected_meta 不匹配时抛错。"""
    npz_path, meta_path = _cache_paths(cache_dir, split)
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"缓存不完整: 缺少 {npz_path} 或 {meta_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in CACHE_ARRAY_KEYS if k not in data]
        if missing:
            raise ValueError(f"缓存不完整: {npz_path} 缺少数组 {missing}")
        feats = torch.from_numpy(np.asarray(data["features"], dtype=np.float32))
        labels = np.asarray(data["labels"], dtype=np.int64)
        ids = np.asarray(data["ids"]).astype(str)
    n = feats.shape[0] if feats.ndim == 2 else -1
    if feats.ndim != 2 or labels.shape != (n,) or ids.shape != (n,):
        raise ValueError(
            f"缓存形状不一致: features {tuple(feats.shape)}, "
            f"labels {labels.shape}, ids {ids.shape}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing_meta = [k for k in META_REQUIRED_KEYS if k not in meta]
    if missing_meta:
        raise ValueError(f"缓存元数据不完整: 缺少键 {missing_meta}")
    if meta["n_samples"] != n or meta["feature_dim"] != feats.shape[1]:
        raise ValueError(
            f"缓存元数据与数组不一致: meta n_samples={meta['n_samples']}, "
            f"feature_dim={meta['feature_dim']} vs 实际 {n}x{feats.shape[1]}"
        )
    if meta["split"] != split:
        raise ValueError(f"缓存 split 不匹配: meta={meta['split']!r}, 请求={split!r}")
    for key, value in (expected_meta or {}).items():
        if meta.get(key) != value:
            raise ValueError(
                f"缓存元数据不匹配: {key} 期望 {value!r}，实际 {meta.get(key)!r}"
            )
    return FeatureCache(ids=ids, labels=labels, features=feats, meta=meta)
