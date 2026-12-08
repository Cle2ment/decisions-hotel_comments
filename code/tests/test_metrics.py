"""metrics 模块单元测试：手算 Accuracy/Macro-F1/召回率/ECE/延迟汇总。"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hotel_sentiment.metrics import (  # noqa: E402
    accuracy,
    compute_metrics,
    expected_calibration_error,
    latency_summary,
    macro_f1,
    per_class_recall,
    predict_labels,
)


def _close(a, b, tol=1e-12):
    assert math.isclose(a, b, rel_tol=0, abs_tol=tol), f"{a} != {b}"


def test_accuracy_and_macro_f1_hand_computed():
    # y_true = [1,1,0,0,1], y_pred = [1,0,0,1,1]
    # TP(1)=2, FN(1)=1, FP(1)=1, TN=1
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 1, 1]
    _close(accuracy(y_true, y_pred), 3 / 5)
    # class1: P=2/3, R=2/3, F1=2/3; class0: P=1/2, R=1/2, F1=1/2
    _close(macro_f1(y_true, y_pred), (2 / 3 + 1 / 2) / 2)
    recalls = per_class_recall(y_true, y_pred)
    _close(recalls["positive_recall"], 2 / 3)
    _close(recalls["negative_recall"], 1 / 2)
    assert recalls["positive_support"] == 3
    assert recalls["negative_support"] == 2


def test_predict_labels_threshold():
    # 阈值 0.5，p >= 0.5 判为正
    assert predict_labels([0.5, 0.49, 1.0, 0.0]).tolist() == [1, 0, 1, 0]


def test_ece_hand_computed_two_bins():
    # n_bins=2: 置信度 0.9,0.6,0.6,0.9 全部预测正确
    # 箱[0,0.5): 空; 箱[0.5,1]: acc=1, conf=(0.9+0.6+0.6+0.9)/4=0.75
    # ECE = |1 - 0.75| = 0.25
    ece = expected_calibration_error([1, 1, 0, 0], [0.9, 0.6, 0.4, 0.1], n_bins=2)
    _close(ece, 0.25)


def test_ece_hand_computed_fifteen_bins():
    # n_bins=15: p=0.9 -> 箱13 (acc=1, conf=0.9), p=0.2 -> 箱12 (acc=1, conf=0.8)
    # ECE = 0.5*|1-0.9| + 0.5*|1-0.8| = 0.15
    ece = expected_calibration_error([1, 0], [0.9, 0.2], n_bins=15)
    _close(ece, 0.15)


def test_ece_perfect_calibration_is_zero():
    # 每个箱内 acc == conf：全部 p=1.0 且全对，ECE=0
    ece = expected_calibration_error([1, 1, 1], [1.0, 1.0, 1.0], n_bins=15)
    _close(ece, 0.0)


def test_ece_uses_predicted_class_confidence():
    # p=0.1 判为负，置信度 0.9；y=0 预测正确
    # n_bins=2 -> 箱[0.5,1]: acc=1, conf=0.9 -> ECE=0.1
    ece = expected_calibration_error([0], [0.1], n_bins=2)
    _close(ece, 0.1)


def test_latency_summary_hand_computed():
    s = latency_summary([10.0, 20.0, 30.0, 40.0])
    assert s["count"] == 4
    _close(s["mean_ms"], 25.0)
    _close(s["median_ms"], 25.0)
    _close(s["min_ms"], 10.0)
    _close(s["max_ms"], 40.0)
    _close(s["p95_ms"], 38.5)  # numpy 线性插值


def test_compute_metrics_combines_all():
    m = compute_metrics(
        [1, 0, 1, 0],
        [0.9, 0.2, 0.6, 0.4],
        n_bins=2,
        latency_ms=[1.0, 2.0, 3.0, 4.0],
    )
    assert m["n_samples"] == 4
    _close(m["accuracy"], 1.0)
    _close(m["macro_f1"], 1.0)
    _close(m["negative_recall"], 1.0)
    _close(m["positive_recall"], 1.0)
    # 全部正确: 箱[0.5,1] conf 均值 = (0.9+0.8+0.6+0.6)/4 = 0.725
    _close(m["ece"], 1.0 - 0.725)
    assert m["latency"]["count"] == 4
    # 结果必须可 JSON 序列化
    import json

    json.dumps(m)


def test_invalid_inputs_raise():
    for bad_call in (
        lambda: accuracy([1], [1, 0]),
        lambda: expected_calibration_error([2], [0.5]),
        lambda: expected_calibration_error([1], [1.5]),
        lambda: expected_calibration_error([], []),
        lambda: latency_summary([]),
        lambda: latency_summary([-1.0]),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad_call} 应抛 ValueError")
