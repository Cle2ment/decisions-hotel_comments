"""温度缩放概率校准（在验证集上拟合，不用测试集）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

_T_MIN, _T_MAX = 0.05, 50.0
_BCE_EPS = 1e-12  # BCE 输入 clamp，避免 0/1 概率触发 torch 警告


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """最小化 NLL 拟合标量温度 T；logits 形状 (N, K)，labels 为类别索引。"""
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    if z.ndim != 2 or z.shape[0] != y.shape[0]:
        raise ValueError(f"logits/labels 形状不匹配: {z.shape} vs {y.shape}")
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, tolerance_grad=1e-10)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(_T_MIN, _T_MAX)
        loss = torch.nn.functional.cross_entropy(z / t, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(_T_MIN, _T_MAX).item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """按温度缩放 logits 并返回 softmax 概率。"""
    if temperature <= 0:
        raise ValueError(f"温度必须为正，得到 {temperature}")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_option_average_temperature(
    prob_current: np.ndarray,
    prob_reversed: np.ndarray,
    labels: np.ndarray,
    source_temperature: float,
) -> float:
    """拟合“双顺序 sigmoid 概率取平均”口径下的共享温度 T（返回 float）。

    口径：推理时先对每个顺序各自计算 ``p = sigmoid(z / T)``（z 为该顺序的
    二分类 logit），再取概率平均 ``p_avg = (p1 + p2) / 2``。已知原始温度
    ``T0`` 时，预测 CSV 中的概率可恢复 logit 差 ``z_i = logit(p_i) * T0``；
    本函数对 ``p_avg(T)`` 最小化二元交叉熵 ``BCE(y, p_avg)`` 拟合 T。

    为什么不能直接 ``fit_temperature(np.mean([logit(p1), logit(p2)]))``：
    那是对“logit 平均再 sigmoid”口径（先平均 logits 后过 sigmoid）做
    softmax 温度拟合，而双顺序推理是“各自 sigmoid 后平均概率”——sigmoid
    与平均的顺序不可交换，两种口径的最优温度与概率形状都不同；对平均概率
    直接套 ``fit_temperature`` 也一样，它最小化的是交叉熵对 softmax 概率，
    与二元 BCE 目标不一致。

    严格校验：概率必须严格在 (0,1)（logit 需有限）、label 只能 0/1、
    温度必须为有限正数；长度须一致且非空。
    """
    arrays = []
    for name, arr in (("prob_current", prob_current), ("prob_reversed", prob_reversed)):
        a = np.array(
            arr, dtype=np.float64, copy=True
        )  # copy：避免 pandas 只读视图触发 torch 警告
        if a.ndim != 1:
            raise ValueError(f"{name} 必须是一维，形状 {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} 含非有限值")
        if a.size == 0 or np.any(a <= 0.0) or np.any(a >= 1.0):
            raise ValueError(f"{name} 的概率必须严格在 (0,1) 内")
        arrays.append(a)
    p1, p2 = arrays
    y = np.array(labels, copy=True)  # copy：同上，避免只读视图进 torch
    if y.shape != p1.shape:
        raise ValueError(f"labels 形状不匹配: {y.shape} vs {p1.shape}")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError(f"labels 只能为 0/1，发现: {sorted(set(y.tolist()))}")
    if not np.isfinite(source_temperature) or source_temperature <= 0:
        raise ValueError(
            f"source_temperature 必须为有限正数，得到 {source_temperature}"
        )

    z1 = torch.logit(torch.as_tensor(p1, dtype=torch.float64)) * source_temperature
    z2 = torch.logit(torch.as_tensor(p2, dtype=torch.float64)) * source_temperature
    y_t = torch.as_tensor(y, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=200, tolerance_grad=1e-10)

    def p_avg(t: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(z1 / t) + torch.sigmoid(z2 / t)) / 2

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(_T_MIN, _T_MAX)
        prob = p_avg(t).clamp(_BCE_EPS, 1.0 - _BCE_EPS)
        loss = torch.nn.functional.binary_cross_entropy(prob, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(_T_MIN, _T_MAX).item())


def option_average_probability(
    prob_current: np.ndarray,
    prob_reversed: np.ndarray,
    source_temperature: float,
    temperature: float,
) -> np.ndarray:
    """按双顺序平均口径计算 p_avg(T)：恢复 logit 差后各自 sigmoid 再平均。"""
    arrays = []
    for name, arr in (("prob_current", prob_current), ("prob_reversed", prob_reversed)):
        a = np.asarray(arr, dtype=np.float64)
        if (
            not np.all(np.isfinite(a))
            or a.size == 0
            or np.any(a <= 0.0)
            or np.any(a >= 1.0)
        ):
            raise ValueError(f"{name} 的概率必须严格在 (0,1) 内")
        arrays.append(a)
    p1, p2 = arrays
    if not (np.isfinite(source_temperature) and source_temperature > 0):
        raise ValueError(
            f"source_temperature 必须为有限正数，得到 {source_temperature}"
        )
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature 必须为有限正数，得到 {temperature}")
    z1 = np.log(p1 / (1.0 - p1)) * source_temperature
    z2 = np.log(p2 / (1.0 - p2)) * source_temperature
    return (
        1.0 / (1.0 + np.exp(-z1 / temperature))
        + 1.0 / (1.0 + np.exp(-z2 / temperature))
    ) / 2


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """等宽分箱 ECE：max 概率置信度与实际正确率的加权差。"""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=-1)
    correct = (probs.argmax(axis=-1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def save_temperature(temperature: float, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"temperature": temperature}, f, indent=2)


def load_temperature(path: str | Path) -> float:
    with open(path, encoding="utf-8") as f:
        return float(json.load(f)["temperature"])
