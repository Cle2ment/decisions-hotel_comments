"""ChnSentiCorp_htl_all 数据加载与确定性分层划分。

约定:
- 输入 CSV 字段为 ``label,review``，``1`` 表示正向、``0`` 表示负向。
- 保留空评论，不修改评论原文（读取时空字段统一表示为空字符串）。
- 按 label 分层、按评论文本分组划分 train/validation/test，保证同一文本
  不会跨划分出现（防止完全重复文本泄漏），且划分对同一 seed 完全确定。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_RATIOS = (0.8, 0.1, 0.1)  # train / validation / test
SPLIT_NAMES = ("train", "validation", "test")
REQUIRED_COLUMNS = ("label", "review")

DEFAULT_SOURCE = Path(
    "vendor/ChineseNlpCorpus/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv"
)
DEFAULT_OUTPUT_DIR = Path("artifacts/data")


@dataclass(frozen=True)
class SplitResult:
    """一次划分的结果：三个 DataFrame（列 id, review, label）与审计信息。"""

    splits: dict[str, pd.DataFrame]
    audit: dict


def load_raw(path: str | Path) -> pd.DataFrame:
    """读取原始 CSV，返回带 ``review,label`` 两列的 DataFrame。

    空评论（NaN）统一表示为空字符串；不改动其他任何字符。
    """
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} 缺少必需字段: {missing}")
    df = df[["review", "label"]].copy()
    df["review"] = df["review"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    bad = sorted(set(df["label"].unique()) - {0, 1})
    if bad:
        raise ValueError(f"label 只能为 0/1，发现: {bad}")
    return df


def _assign_groups(
    counts: np.ndarray, ratios: tuple[float, float, float]
) -> np.ndarray:
    """按累计行数把已打乱顺序的文本组分配到 0/1/2（train/val/test）。

    counts 为每组行数（顺序已由调用方按 seed 打乱）。返回与 counts 等长的
    划分编号数组，使各划分行数尽量接近 ratios。
    """
    total = int(counts.sum())
    bounds = np.array([total * ratios[0], total * (ratios[0] + ratios[1])])
    cum_after = np.cumsum(counts)  # 每组结束时的累计行数
    # 组中点落在哪个区间就归入哪个划分，边界处更均衡。
    midpoints = cum_after - counts / 2.0
    return np.searchsorted(bounds, midpoints, side="right").astype(int)


def prepare_splits(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> SplitResult:
    """对 ``load_raw`` 的结果做确定性分层划分。

    - 每个 label 内部按评论文本分组，同一文本的所有行始终进入同一划分；
    - 组顺序由 ``np.random.default_rng(seed)`` 决定，跨 label 使用同一 rng
      依次消耗，保证整体可复现；
    - 输出 id 形如 ``train-000001``，全局唯一。
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios 必须为和为 1 的三元组，收到: {ratios}")

    rng = np.random.default_rng(seed)
    buckets: dict[str, list[pd.DataFrame]] = {name: [] for name in SPLIT_NAMES}

    for label in sorted(df["label"].unique()):
        sub = df[df["label"] == label]
        counts = sub.groupby("review", sort=True).size()
        texts = counts.index.to_numpy()
        sizes = counts.to_numpy()
        order = rng.permutation(len(texts))
        texts, sizes = texts[order], sizes[order]
        assignment = _assign_groups(sizes, ratios)
        text_to_split = dict(zip(texts.tolist(), assignment.tolist()))
        split_ids = sub["review"].map(text_to_split).to_numpy()
        for code, name in enumerate(SPLIT_NAMES):
            part = sub[split_ids == code]
            if not part.empty:
                buckets[name].append(part)

    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        parts = buckets[name]
        merged = (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=["review", "label"])
        )
        # 保持划分内顺序确定：按原始行序排列后再编号。
        merged = merged.sort_index(kind="stable").reset_index(drop=True)
        merged.insert(0, "id", [f"{name}-{i + 1:06d}" for i in range(len(merged))])
        splits[name] = merged[["id", "review", "label"]]

    audit = _build_audit(splits, seed=seed, ratios=ratios, source_rows=len(df))
    return SplitResult(splits=splits, audit=audit)


def _build_audit(
    splits: dict[str, pd.DataFrame],
    seed: int,
    ratios: tuple[float, float, float],
    source_rows: int,
) -> dict:
    """汇总划分统计并做泄漏检查（任何一项失败直接抛错）。

    ``source_rows`` 为划分前的输入行数，用于证明没有输入行丢失。
    """
    total = sum(len(df) for df in splits.values())
    per_split: dict[str, dict] = {}
    for name, df in splits.items():
        labels = df["label"].value_counts().to_dict()
        per_split[name] = {
            "rows": int(len(df)),
            "positive": int(labels.get(1, 0)),
            "negative": int(labels.get(0, 0)),
            "empty_reviews": int((df["review"] == "").sum()),
            "fraction": round(len(df) / total, 6) if total else 0.0,
        }

    all_ids = pd.concat([df["id"] for df in splits.values()], ignore_index=True)
    id_unique = bool(all_ids.is_unique)

    text_sets = {name: set(df["review"]) for name, df in splits.items()}
    cross_split_overlap = {
        f"{a}&{b}": len(text_sets[a] & text_sets[b])
        for i, a in enumerate(SPLIT_NAMES)
        for b in SPLIT_NAMES[i + 1 :]
    }
    no_text_leakage = all(v == 0 for v in cross_split_overlap.values())

    row_count_preserved = total == source_rows
    checks = {
        "ids_unique_across_splits": id_unique,
        "no_exact_text_overlap_across_splits": no_text_leakage,
        "row_count_preserved": row_count_preserved,
    }
    if not id_unique:
        raise AssertionError("划分结果存在重复 id")
    if not no_text_leakage:
        raise AssertionError(f"划分间存在完全重复文本: {cross_split_overlap}")
    if not row_count_preserved:
        raise AssertionError(
            f"划分后总行数 {total} 与输入行数 {source_rows} 不一致，存在行丢失/重复"
        )

    return {
        "seed": seed,
        "ratios": {"train": ratios[0], "validation": ratios[1], "test": ratios[2]},
        "source_rows": int(source_rows),
        "total_rows": int(total),
        "splits": per_split,
        "cross_split_text_overlap": cross_split_overlap,
        "checks": checks,
    }


def _sha256_file(path: str | Path) -> str:
    """流式计算文件 SHA-256，用于在 audit 中冻结源数据版本。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_splits(
    result: SplitResult,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    source_path: str | Path | None = None,
) -> dict[str, Path]:
    """把划分写成 CSV 与 audit.json，返回写出的文件路径。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, df in result.splits.items():
        path = output_dir / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        written[name] = path
    audit = dict(result.audit)
    if source_path is not None:
        audit["source"] = str(source_path)
        audit["source_sha256"] = _sha256_file(source_path)
    audit_path = output_dir / "audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    written["audit"] = audit_path
    return written
