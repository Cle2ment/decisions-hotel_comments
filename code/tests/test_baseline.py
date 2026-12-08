"""baseline 模块最小训练/预测测试（需要 scikit-learn，缺失时跳过）。"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import sklearn  # noqa: F401

    HAS_SKLEARN = True
except ModuleNotFoundError:
    HAS_SKLEARN = False

if HAS_SKLEARN:
    from hotel_sentiment.baseline import (
        load_model,
        predict_proba_positive,
        run_baseline,
        save_model,
        train,
    )

_POS = [
    "房间很大很干净，服务也好",
    "早餐丰富，位置方便",
    "性价比高，下次还来",
    "床很舒服，安静",
]
_NEG = [
    "房间又小又脏",
    "服务太差，再也不会来",
    "隔音很差，晚上很吵",
    "设施陈旧，不值得",
]


def _toy_split(prefix: str, repeat: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(repeat):
        for j, t in enumerate(_POS):
            rows.append({"id": f"{prefix}-p{i}{j}", "review": t, "label": 1})
        for j, t in enumerate(_NEG):
            rows.append({"id": f"{prefix}-n{i}{j}", "review": t, "label": 0})
    return pd.DataFrame(rows)


def _require_sklearn():
    if not HAS_SKLEARN:
        print("SKIP: scikit-learn 未安装，跳过 baseline 测试")
        return False
    return True


def test_train_and_predict_proba():
    if not _require_sklearn():
        return
    train_df = _toy_split("train", repeat=5)
    model = train(train_df["review"], train_df["label"], seed=42)
    probs = predict_proba_positive(model, ["房间很干净", "太脏了", ""])
    assert probs.shape == (3,)
    assert np.all((probs >= 0) & (probs <= 1))
    assert probs[0] > probs[1], "正向文本概率应高于负向文本"


def test_model_save_load_roundtrip(tmp_path=None):
    if not _require_sklearn():
        return
    import tempfile

    train_df = _toy_split("train", repeat=5)
    model = train(train_df["review"], train_df["label"], seed=42)
    texts = ["服务不错", "很糟糕"]
    with tempfile.TemporaryDirectory() as tmp:
        path = save_model(model, Path(tmp) / "m.joblib")
        loaded = load_model(path)
        np.testing.assert_allclose(
            predict_proba_positive(model, texts),
            predict_proba_positive(loaded, texts),
        )


def test_run_baseline_end_to_end():
    if not _require_sklearn():
        return
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        metrics = run_baseline(
            _toy_split("train", repeat=5),
            _toy_split("validation"),
            _toy_split("test"),
            output_dir=out,
            seed=42,
            measure_latency=True,
        )
        for name in ("validation", "test"):
            m = metrics["splits"][name]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["macro_f1"] <= 1.0
            assert 0.0 <= m["ece"] <= 1.0
            assert m["latency"]["count"] == 24
            pred = pd.read_csv(out / f"{name}_predictions.csv", encoding="utf-8")
            assert list(pred.columns) == [
                "id",
                "review",
                "label",
                "prob_positive",
                "prob_negative",
                "confidence",
                "prediction",
                "correct",
                "latency_ms",
            ]
            assert len(pred) == 24
            # prob_negative 与 confidence 定义校验
            np.testing.assert_allclose(
                pred["prob_negative"], 1.0 - pred["prob_positive"], atol=1e-9
            )
            np.testing.assert_allclose(
                pred["confidence"],
                np.maximum(pred["prob_positive"], pred["prob_negative"]),
                atol=1e-9,
            )
            assert (pred["latency_ms"] >= 0).all()
        for key in ("model", "validation_predictions", "test_predictions", "metrics"):
            assert Path(metrics["artifacts"][key]).exists()
        saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert saved["seed"] == 42
