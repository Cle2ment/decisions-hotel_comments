"""fit_option_average_temperature（双顺序平均口径温度）的测试。

真实 J validation 数据依赖 artifacts（不提交 Git），缺失时自动跳过；
其余用合成数据复现同一数学公式，保证离线可跑。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hotel_sentiment.calibration import (
    fit_option_average_temperature,
    option_average_probability,
)

ROOT = Path(__file__).resolve().parents[2]
J_CSV = (
    ROOT
    / "artifacts"
    / "runs"
    / "deep_optimization"
    / "rotation"
    / "prompt_order_J"
    / "validation_prompt_order_predictions.csv"
)
J_T0 = 1.1399828627906363
J_T_TARGET = 1.071358855
J_F1_TARGET = 0.898657
J_ECE_TARGET = 0.02080965


def make_synthetic(n=800, t_true=1.3, seed=3):
    """生成两顺序同分布样本：p=sigmoid(z/T_true)，标签从 Bernoulli(p_avg) 抽样。

    标签必须随机抽样而非取阈值：确定性标签与模型族完全可分时，T→0 会把
    预测无限锐化到硬标签、BCE 单调趋 0，不存在内部最优温度（真实人工
    标签有噪声才会出现内部极小值）。
    """
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 1.0, n)
    z2 = rng.normal(0.0, 1.0, n)
    p1 = 1.0 / (1.0 + np.exp(-z1 / t_true))
    p2 = 1.0 / (1.0 + np.exp(-z2 / t_true))
    p_avg = (p1 + p2) / 2
    labels = rng.binomial(1, p_avg)
    return p1, p2, labels


def bce_grid(p1, p2, labels, grid, source_temperature=1.0):
    """独立 numpy 网格搜索最优温度（与被测实现不同代码路径）。"""
    z1 = np.log(p1 / (1 - p1)) * source_temperature
    z2 = np.log(p2 / (1 - p2)) * source_temperature
    y = labels.astype(np.float64)
    best_t, best_loss = None, np.inf
    for t in grid:
        p = (1 / (1 + np.exp(-z1 / t)) + 1 / (1 + np.exp(-z2 / t))) / 2
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        if loss < best_loss:
            best_t, best_loss = t, loss
    return best_t, best_loss


def test_same_distribution_recovers_true_temperature():
    """同分布极限：source_temperature 用生成时的真实温度，应恢复出该温度。"""
    p1, p2, labels = make_synthetic(n=8000, t_true=1.3, seed=3)
    t_fit = fit_option_average_temperature(p1, p2, labels, source_temperature=1.3)
    assert t_fit == pytest.approx(1.3, rel=0.05)


def test_matches_independent_grid_search():
    p1, p2, labels = make_synthetic(n=40000, t_true=0.9, seed=11)
    t_fit = fit_option_average_temperature(p1, p2, labels, source_temperature=0.9)
    grid = np.linspace(0.5, 1.6, 221)
    best_t, best_loss = bce_grid(p1, p2, labels, grid, source_temperature=0.9)
    # 有限样本的 BCE 曲线在最优点附近较平，允许采样方差；损失占优是硬性保证
    assert t_fit == pytest.approx(best_t, abs=0.05)
    # 拟合温度的损失不劣于网格最优（同口径 numpy 计算）
    z1 = np.log(p1 / (1 - p1)) * 0.9
    z2 = np.log(p2 / (1 - p2)) * 0.9
    y = labels.astype(np.float64)

    def loss_at(t):
        p = (1 / (1 + np.exp(-z1 / t)) + 1 / (1 + np.exp(-z2 / t))) / 2
        return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))

    assert loss_at(t_fit) <= best_loss + 1e-9
    assert loss_at(t_fit) < loss_at(0.9)  # 相比沿用推理温度有改进


def test_output_matches_direct_joint_formula():
    p1, p2, labels = make_synthetic(n=200, seed=5)
    t_fit = fit_option_average_temperature(p1, p2, labels, source_temperature=1.0)
    got = option_average_probability(p1, p2, source_temperature=1.0, temperature=t_fit)
    z1, z2 = np.log(p1 / (1 - p1)), np.log(p2 / (1 - p2))
    want = (1 / (1 + np.exp(-z1 / t_fit)) + 1 / (1 + np.exp(-z2 / t_fit))) / 2
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert ((0 < got) & (got < 1)).all()


def test_input_validation():
    p1, p2, labels = make_synthetic(n=50)
    with pytest.raises(ValueError, match="有限正数"):
        fit_option_average_temperature(p1, p2, labels, source_temperature=0.0)
    with pytest.raises(ValueError, match="严格在 \\(0,1\\)"):
        bad = p1.copy()
        bad[0] = 1.0  # 概率=1 不可取 logit
        fit_option_average_temperature(bad, p2, labels, source_temperature=1.0)
    with pytest.raises(ValueError, match="含非有限"):
        bad_nan = p1.copy()
        bad_nan[3] = np.nan
        fit_option_average_temperature(bad_nan, p2, labels, source_temperature=1.0)
    with pytest.raises(ValueError, match="只能为 0/1"):
        fit_option_average_temperature(p1, p2, labels + 2, source_temperature=1.0)
    with pytest.raises(ValueError, match="形状不匹配"):
        fit_option_average_temperature(p1[:-1], p2, labels, source_temperature=1.0)


@pytest.mark.skipif(
    not J_CSV.is_file(), reason="artifacts 中的 J validation 文件不存在"
)
def test_real_j_validation_recovers_expected_values():
    """真实 J 数据：恢复温度/平均口径 F1/ECE 与独立分析的期望值一致。"""
    import pandas as pd

    from hotel_sentiment.metrics import expected_calibration_error, macro_f1

    df = pd.read_csv(J_CSV, keep_default_na=False)
    p1 = df["prob_positive_current"].to_numpy(np.float64).copy()
    p2 = df["prob_positive_current_reversed"].to_numpy(np.float64).copy()
    y = df["label"].to_numpy()
    assert not np.any((p1 <= 0) | (p1 >= 1))
    t_fit = fit_option_average_temperature(p1, p2, y, source_temperature=J_T0)
    assert t_fit == pytest.approx(J_T_TARGET, rel=1e-4), t_fit
    p_avg = option_average_probability(
        p1, p2, source_temperature=J_T0, temperature=t_fit
    )
    assert macro_f1(y, (p_avg >= 0.5).astype(int)) == pytest.approx(
        J_F1_TARGET, abs=1e-4
    )
    # ECE 用 core 的二元口径（prob_positive 直接分箱），与项目评测一致
    assert expected_calibration_error(y, p_avg) == pytest.approx(J_ECE_TARGET, abs=5e-3)
