"""传统机器学习基线：字符 n-gram TF-IDF + LogisticRegression。

用途:
- 作为 Laya 深度模型的对照基线，输出与正式评价完全一致的指标口径；
- 保存模型（joblib）、验证/测试逐条预测 CSV 与 metrics JSON。

说明:
- 字符 n-gram 适合中文（无需分词），空评论会退化为零向量，仍可得概率；
- LogisticRegression 输出的正类概率直接用于阈值 0.5 的预测与 ECE。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .metrics import DEFAULT_N_BINS, DEFAULT_THRESHOLD, compute_metrics, predict_labels

DEFAULT_SEED = 42
CHAR_NGRAM_RANGE = (1, 2)
LOGREG_C = 1.0
LOGREG_MAX_ITER = 1000


def build_pipeline(
    ngram_range: tuple[int, int] = CHAR_NGRAM_RANGE,
    C: float = LOGREG_C,
    class_weight: str | dict | None = None,
    max_iter: int = LOGREG_MAX_ITER,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """构造 TF-IDF(char n-gram) + LogisticRegression 流水线。"""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=ngram_range, min_df=1),
            ),
            (
                "logreg",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=seed,
                ),
            ),
        ]
    )


def train(
    texts,
    labels,
    seed: int = DEFAULT_SEED,
    **pipeline_kwargs,
) -> Pipeline:
    """训练基线并返回已拟合的 Pipeline。"""
    y = np.asarray(labels, dtype=int).ravel()
    x = [str(t) for t in texts]
    if len(x) != y.size or y.size == 0:
        raise ValueError("texts 与 labels 长度不一致或为空")
    pipeline = build_pipeline(seed=seed, **pipeline_kwargs)
    pipeline.fit(x, y)
    return pipeline


def predict_proba_positive(pipeline: Pipeline, texts) -> np.ndarray:
    """返回每条文本的正类（label=1）概率。"""
    x = [str(t) for t in texts]
    proba = pipeline.predict_proba(x)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"模型未见过正类，classes_={classes}")
    return proba[:, classes.index(1)]


def predict_with_latency(pipeline: Pipeline, texts) -> tuple[np.ndarray, list[float]]:
    """逐条预测正类概率并记录单条耗时（毫秒），用于延迟报告。"""
    probs: list[float] = []
    latencies: list[float] = []
    for text in texts:
        start = time.perf_counter()
        p = predict_proba_positive(pipeline, [str(text)])[0]
        latencies.append((time.perf_counter() - start) * 1000.0)
        probs.append(float(p))
    return np.asarray(probs, dtype=float), latencies


def save_model(pipeline: Pipeline, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(path: str | Path) -> Pipeline:
    return joblib.load(path)


def _predictions_frame(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    latencies: list[float] | None = None,
) -> pd.DataFrame:
    probs = np.asarray(probs, dtype=float)
    out = df[["id", "review", "label"]].copy()
    out["prob_positive"] = probs
    out["prob_negative"] = 1.0 - probs
    # 预测类别置信度：模型对所预测类别的概率。
    out["confidence"] = np.maximum(probs, 1.0 - probs)
    out["prediction"] = predict_labels(probs, threshold)
    out["correct"] = (out["prediction"] == out["label"]).astype(int)
    if latencies is not None:
        if len(latencies) != len(out):
            raise ValueError("latencies 长度与预测行数不一致")
        out["latency_ms"] = [float(v) for v in latencies]
    return out


def evaluate_split(
    model: Pipeline,
    df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = DEFAULT_N_BINS,
    measure_latency: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """在单个划分上评估：返回 (metrics dict, 逐条预测 DataFrame)。"""
    if measure_latency:
        probs, latencies = predict_with_latency(model, df["review"])
    else:
        probs = predict_proba_positive(model, df["review"])
        latencies = None
    split_metrics = compute_metrics(
        df["label"], probs, threshold=threshold, n_bins=n_bins, latency_ms=latencies
    )
    predictions = _predictions_frame(df, probs, threshold, latencies=latencies)
    return split_metrics, predictions


def run_validation(
    model: Pipeline,
    validation_df: pd.DataFrame,
    output_dir: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = DEFAULT_N_BINS,
    measure_latency: bool = True,
) -> dict:
    """只评估 validation（模型选择用途，绝不接触 test），写出逐条预测 CSV。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_metrics, predictions = evaluate_split(
        model,
        validation_df,
        threshold=threshold,
        n_bins=n_bins,
        measure_latency=measure_latency,
    )
    predictions.to_csv(
        output_dir / "validation_predictions.csv", index=False, encoding="utf-8"
    )
    return split_metrics


def run_baseline(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int = DEFAULT_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = DEFAULT_N_BINS,
    measure_latency: bool = True,
    **pipeline_kwargs,
) -> dict:
    """训练基线并写出模型、逐条预测与指标 JSON。

    返回 metrics dict（同时写入 ``output_dir/metrics.json``）。延迟逐条测量
    （``measure_latency=False`` 可关闭，用于快速冒烟）。``pipeline_kwargs``
    透传给 ``build_pipeline``（如 ngram_range、C、class_weight）。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = train(train_df["review"], train_df["label"], seed=seed, **pipeline_kwargs)
    model_path = save_model(model, output_dir / "baseline_tfidf_logreg.joblib")

    metrics: dict = {"seed": seed, "threshold": threshold, "splits": {}}
    for name, df in (("validation", validation_df), ("test", test_df)):
        split_metrics, predictions = evaluate_split(
            model,
            df,
            threshold=threshold,
            n_bins=n_bins,
            measure_latency=measure_latency,
        )
        metrics["splits"][name] = split_metrics
        pred_path = output_dir / f"{name}_predictions.csv"
        predictions.to_csv(pred_path, index=False, encoding="utf-8")

    metrics["artifacts"] = {
        "model": str(model_path),
        "validation_predictions": str(output_dir / "validation_predictions.csv"),
        "test_predictions": str(output_dir / "test_predictions.csv"),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics["artifacts"]["metrics"] = str(metrics_path)
    return metrics
