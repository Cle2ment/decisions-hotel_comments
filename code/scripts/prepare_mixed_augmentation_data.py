"""把复核后的混合评论加入训练集，并留出未参与训练的混合评论切片。

- train = 审核版 train + 107 条（57 正 / 50 负，类先验基本不变）
- validation = 审核版 validation（不动，仍用于选优与校准）
- mixed_holdout = 674 条混合切片中**未被用于训练**的 567 条（源标签）

不读取、不修改 test。输出到 artifacts/mixed_augmentation/data/。

用法（在 code/ 下执行）::

    uv run python scripts/prepare_p1_mixed_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "artifacts/external_audit"
OUT = ROOT / "artifacts/mixed_augmentation/data"


def main() -> int:
    train = pd.read_csv(ROOT / "artifacts/data/train.csv")
    validation = pd.read_csv(ROOT / "artifacts/data/validation.csv")
    reviewed = pd.read_csv(AUDIT / "mixed_slice/mixed_reviewed_107.csv")
    candidates = pd.read_csv(AUDIT / "online_shopping_hotel_mixed_candidates.csv")

    extra = reviewed[["id", "review", "label"]].copy()
    if set(extra.id) & set(train.id):
        raise SystemExit("新增样本与 train 存在 id 冲突")
    augmented = pd.concat([train, extra], ignore_index=True)
    holdout = candidates[~candidates.id.isin(set(extra.id))][["id", "text", "label"]]
    holdout = holdout.rename(columns={"text": "review"})

    OUT.mkdir(parents=True, exist_ok=True)
    augmented.to_csv(OUT / "train.csv", index=False)
    validation.to_csv(OUT / "validation.csv", index=False)
    holdout.to_csv(OUT / "mixed_holdout.csv", index=False)

    print(
        f"train {len(train)} -> {len(augmented)} "
        f"(pos {int(augmented.label.sum())}, neg {int((augmented.label == 0).sum())})"
    )
    print(f"validation {len(validation)}; mixed_holdout {len(holdout)}")
    print(f"holdout 与新增训练样本 id 交集: {len(set(holdout.id) & set(extra.id))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
