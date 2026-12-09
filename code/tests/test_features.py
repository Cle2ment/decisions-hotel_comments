"""features 的池化 / 提取 / 缓存测试（用假编码器与假 tokenizer，不下载权重）。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hotel_sentiment.features import (
    extract_features,
    load_feature_cache,
    masked_mean_pool,
    save_feature_cache,
)


class FakeTokenizer:
    """字符 -> id 的确定性假 tokenizer；记录调用参数以固定口径。"""

    pad_token_id = 0

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self, text, add_special_tokens=True, truncation=False, max_length=None
    ):
        self.calls.append(
            {
                "add_special_tokens": add_special_tokens,
                "truncation": truncation,
                "max_length": max_length,
            }
        )
        ids = [ord(c) % 50 + 1 for c in text]  # 1..50，0 保留为 pad
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


class FakeEncoder(torch.nn.Module):
    """逐 token 嵌入（与位置无关）的假编码器，返回 .last_hidden_state。"""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(64, dim)

    def forward(self, input_ids=None, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


# ---------------------------------------------------------------- 池化


def test_masked_mean_pool_matches_manual():
    torch.manual_seed(0)
    hidden = torch.randn(3, 5, 4)
    mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.long
    )
    pooled = masked_mean_pool(hidden, mask)
    for i in range(3):
        n = int(mask[i].sum())
        assert torch.allclose(pooled[i], hidden[i, :n].mean(dim=0))


def test_masked_mean_pool_ignores_padding():
    torch.manual_seed(1)
    hidden = torch.randn(1, 4, 6)
    pooled_short = masked_mean_pool(hidden[:, :2], torch.ones(1, 2, dtype=torch.long))
    pooled_long = masked_mean_pool(hidden, torch.tensor([[1, 1, 0, 0]]))
    assert torch.allclose(pooled_short, pooled_long)


def test_masked_mean_pool_rejects_all_zero_mask_row():
    hidden = torch.randn(2, 3, 4)
    mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="空文本"):
        masked_mean_pool(hidden, mask)


def test_masked_mean_pool_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="不一致"):
        masked_mean_pool(torch.randn(2, 3, 4), torch.ones(2, 5, dtype=torch.long))


# ---------------------------------------------------------------- 提取


def test_extract_features_shape_dtype_and_values():
    torch.manual_seed(2)
    encoder = FakeEncoder(dim=8)
    tok = FakeTokenizer()
    texts = ["好", "差", "很好"]
    feats = extract_features(encoder, tok, texts, max_len=16, batch_size=2)
    assert feats.shape == (3, 8)
    assert feats.dtype == torch.float32
    assert feats.device.type == "cpu"
    for i, text in enumerate(texts):
        ids = torch.tensor([[ord(c) % 50 + 1 for c in text]])
        expected = encoder(input_ids=ids).last_hidden_state.mean(dim=1)
        assert torch.allclose(feats[i], expected[0])


def test_extract_features_uses_no_special_tokens_and_truncates():
    encoder = FakeEncoder(dim=4)
    tok = FakeTokenizer()
    text = "abcdefghijklmnopqrst"  # 20 字符
    feats = extract_features(encoder, tok, [text], max_len=7, batch_size=1)
    assert tok.calls == [
        {"add_special_tokens": False, "truncation": True, "max_length": 7}
    ]
    ids = torch.tensor([[ord(c) % 50 + 1 for c in text[:7]]])
    expected = encoder(input_ids=ids).last_hidden_state.mean(dim=1)
    assert torch.allclose(feats[0], expected[0])


def test_extract_features_batch_size_does_not_change_result():
    torch.manual_seed(3)
    encoder = FakeEncoder(dim=8)
    texts = ["房间很干净", "服务差", "位置好", "隔音不行"]
    one = extract_features(encoder, FakeTokenizer(), texts, batch_size=1)
    three = extract_features(encoder, FakeTokenizer(), texts, batch_size=3)
    assert torch.allclose(one, three)


def test_extract_features_rejects_empty_text():
    with pytest.raises(ValueError, match="token 数为 0"):
        extract_features(FakeEncoder(), FakeTokenizer(), ["", "好"], batch_size=1)


def test_extract_features_rejects_empty_list():
    with pytest.raises(ValueError, match="texts 为空"):
        extract_features(FakeEncoder(), FakeTokenizer(), [])


# ---------------------------------------------------------------- 缓存


def make_cache_inputs():
    ids = np.array(["train-000001", "train-000002", "train-000003"])
    labels = np.array([1, 0, 1], dtype=np.int64)
    torch.manual_seed(4)
    feats = torch.randn(3, 8)
    meta = {
        "model_id": "convaiinnovations/laya-multilingual",
        "revision": "abc123",
        "max_len": 512,
        "pooling": "masked_mean_last_hidden_state",
        "special_tokens": "add_special_tokens=False",
        "split": "train",
        "n_samples": 3,
        "feature_dim": 8,
        "source_csv": "train.csv",
        "source_sha256": "deadbeef",
    }
    return ids, labels, feats, meta


def test_cache_roundtrip(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    save_feature_cache(tmp_path, "train", ids, labels, feats, meta)
    cache = load_feature_cache(tmp_path, "train")
    assert cache.ids.tolist() == ids.tolist()
    assert cache.labels.tolist() == labels.tolist()
    assert torch.equal(cache.features, feats)
    assert cache.meta == meta


def test_cache_expected_meta_match_and_mismatch(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    save_feature_cache(tmp_path, "train", ids, labels, feats, meta)
    ok = load_feature_cache(tmp_path, "train", expected_meta={"revision": "abc123"})
    assert ok.meta["revision"] == "abc123"
    with pytest.raises(ValueError, match="revision"):
        load_feature_cache(tmp_path, "train", expected_meta={"revision": "other"})


def test_cache_missing_files_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="缓存不完整"):
        load_feature_cache(tmp_path, "train")


def test_cache_missing_array_rejected(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    save_feature_cache(tmp_path, "train", ids, labels, feats, meta)
    npz_path = tmp_path / "train.npz"
    with np.load(npz_path) as data:
        np.savez(npz_path, features=data["features"], labels=data["labels"])  # 去掉 ids
    with pytest.raises(ValueError, match="缺少数组"):
        load_feature_cache(tmp_path, "train")


def test_cache_missing_meta_key_rejected(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    bad_meta = {k: v for k, v in meta.items() if k != "source_sha256"}
    npz_path = tmp_path / "train.npz"
    np.savez(npz_path, features=feats.numpy(), labels=labels, ids=ids)
    (tmp_path / "train.meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="元数据不完整"):
        load_feature_cache(tmp_path, "train")


def test_cache_shape_mismatch_rejected(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    save_feature_cache(tmp_path, "train", ids, labels, feats, meta)
    np.savez(tmp_path / "train.npz", features=feats.numpy(), labels=labels[:2], ids=ids)
    with pytest.raises(ValueError, match="形状不一致"):
        load_feature_cache(tmp_path, "train")


def test_cache_meta_count_mismatch_rejected(tmp_path):
    ids, labels, feats, meta = make_cache_inputs()
    bad_meta = {**meta, "n_samples": 99}
    with pytest.raises(ValueError, match="n_samples"):
        save_feature_cache(tmp_path, "train", ids, labels, feats, bad_meta)


def test_save_cache_rejects_bad_labels(tmp_path):
    ids, _labels, feats, meta = make_cache_inputs()
    with pytest.raises(ValueError, match="0/1"):
        save_feature_cache(tmp_path, "train", ids, np.array([1, 0, 2]), feats, meta)
