"""crossfit 校准 runner 的轻量测试：分折/OOF 合并/配置/禁 test（不训练）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# 追加而非前置：扁平布局下 src/ 已是顶层模块，scripts/ 内有同名 predict.py，
# 前置会让后续测试误导入 scripts/predict.py。
sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))

from run_crossfit_calibration import (  # ty: ignore[import-not-found]
    N_SPLITS,
    RANDOM_STATE,
    REFERENCE,
    TRAIN_ARGS,
    build_folds,
    ensure_no_test,
    merge_oof,
)


def json_load(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def make_merged(n_groups=60, seed=0):
    """构造带重复 review 组的合并数据（id,review,label,source_split）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        review = f"评论组{g}的文本内容"
        label = int(g % 2 == 0)
        n_copies = int(rng.integers(1, 4))  # 每组 1~3 条重复文本
        for _ in range(n_copies):
            rows.append(
                {
                    "id": f"r{len(rows)}",
                    "review": review,
                    "label": label,
                    "source_split": "train",
                }
            )
    return pd.DataFrame(rows)


def test_build_folds_no_overlap_and_audit(tmp_path):
    merged = make_merged()
    folds = build_folds(merged, tmp_path)
    assert len(folds) == N_SPLITS
    seen_val = set()

    for fold in folds:
        tr = pd.read_csv(fold["data_dir"] / "train.csv", keep_default_na=False)
        va = pd.read_csv(fold["data_dir"] / "validation.csv", keep_default_na=False)
        # 组（review 文本）零重叠
        assert not (set(tr["review"]) & set(va["review"]))
        # audit 与实际一致
        audit = json_load(fold["data_dir"] / "audit.json")
        assert audit["n_train"] == len(tr) and audit["n_validation"] == len(va)
        assert audit["train_validation_text_overlap"] == 0
        assert {int(k): v for k, v in audit["train_label_counts"].items()} == (
            tr["label"].value_counts().to_dict()
        )
        # 折内 train ∪ validation = 全体样本
        assert len(tr) + len(va) == len(merged)
        seen_val |= set(va["id"])
    # OOF（各折 validation 并集）覆盖全部样本且不重复
    assert len(seen_val) == len(merged)
    # 分层大致均衡：每折 validation 两类都存在
    for fold in folds:
        va = pd.read_csv(fold["data_dir"] / "validation.csv")
        assert set(va["label"].unique()) == {0, 1}


def test_build_folds_deterministic(tmp_path):
    merged = make_merged()
    f1 = build_folds(merged, tmp_path / "a")
    f2 = build_folds(merged, tmp_path / "b")
    for a, b in zip(f1, f2):
        ta = pd.read_csv(a["data_dir"] / "train.csv")
        tb = pd.read_csv(b["data_dir"] / "train.csv")
        pd.testing.assert_frame_equal(ta, tb)


def test_ensure_no_test_guard():
    assert ensure_no_test(Path("oof_predictions.csv")) == Path("oof_predictions.csv")
    with pytest.raises(ValueError, match="test"):
        ensure_no_test(Path("test_predictions.csv"))


def test_merge_oof_dedup_and_columns(tmp_path):
    frames = [
        pd.DataFrame(
            {
                "id": ["a", "b"],
                "label": [1, 0],
                "prob_positive_avg": [0.9, 0.1],
                "prob_positive": [0.88, 0.12],
                "prediction": [1, 0],
            }
        ),
        pd.DataFrame(
            {
                "id": ["c"],
                "label": [1],
                "prob_positive_avg": [0.7],
                "prob_positive": [0.71],
                "prediction": [1],
            }
        ),
    ]
    oof = merge_oof(frames, tmp_path / "oof_predictions.csv")
    assert len(oof) == 3
    assert list(oof["id"]) == ["a", "b", "c"]
    assert oof["label"].tolist() == [1, 0, 1]
    # 合并文件名不含 test（fit_isotonic_calibrator 的禁 test 防线）
    assert "test" not in (tmp_path / "oof_predictions.csv").stem


def test_config_matches_spec():
    """折配置与任务规定逐项一致。"""
    assert TRAIN_ARGS == {
        "epochs": 6,
        "micro_batch": 1,
        "grad_accum": 32,
        "head_lr": 5e-4,
        "weight_decay": 0.01,
        "seed": 13,
    }
    assert N_SPLITS == 3 and RANDOM_STATE == 2026
    assert REFERENCE == {"macro_f1": 0.9089, "oof_ece": 0.0146}


def test_merge_rejects_duplicate_ids(tmp_path):
    frames = [
        pd.DataFrame(
            {
                "id": ["a"],
                "label": [1],
                "prob_positive_avg": [0.9],
                "prob_positive": [0.9],
                "prediction": [1],
            }
        ),
        pd.DataFrame(
            {
                "id": ["a"],
                "label": [0],
                "prob_positive_avg": [0.1],
                "prob_positive": [0.1],
                "prediction": [0],
            }
        ),
    ]
    with pytest.raises(RuntimeError, match="id 重复"):
        merge_oof(frames, tmp_path / "oof_predictions.csv")
