"""温度缩放与保序回归概率校准（在验证集上拟合，不用测试集）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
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


# ---------------------------------------------------------------- isotonic 校准


def _validate_prob_labels(prob_positive, labels) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(prob_positive, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel()
    if p.size == 0 or p.shape != y.shape:
        raise ValueError(
            f"prob_positive/labels 形状不匹配或为空: {p.shape} vs {y.shape}"
        )
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("prob_positive 必须位于 [0, 1]")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError(f"labels 只能为 0/1，发现: {sorted(set(y.tolist()))}")
    return p, y.astype(int)


def fit_isotonic(prob_positive, labels):
    """在 (prob_positive, labels) 上拟合保序回归校准器。

    固定 ``out_of_bounds="clip"``（训练范围外的概率截断到端点拟合值）、
    ``y_min=0, y_max=1``；只能在 validation 上拟合，禁止接触 test。
    """
    from sklearn.isotonic import IsotonicRegression

    p, y = _validate_prob_labels(prob_positive, labels)
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(p, y)
    return model


def apply_isotonic(model, prob_positive) -> np.ndarray:
    """用已拟合的概率校准器变换正类概率，返回 clip 到 [0,1] 的数组。

    ``model`` 可以是任何带 ``predict`` 方法的已拟合校准器（单个
    IsotonicRegression、``HistogramCalibrator``、``PlattCalibrator``、
    ``DirectionPreservingCalibrator`` 等），
    也可以是这类模型的列表/元组（bagging）：列表时逐模型 predict 后取均值
    再 clip，降低单模型方差。空列表或非法类型明确报错。对 isotonic 模型
    行为与既有版本一致。
    """
    p = np.asarray(prob_positive, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("prob_positive 为空")
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("prob_positive 必须位于 [0, 1]")
    if isinstance(model, (list, tuple)):
        if len(model) == 0:
            raise ValueError("isotonic 模型列表为空（bagging 至少需要 1 个模型）")
        bad = [i for i, m in enumerate(model) if not hasattr(m, "predict")]
        if bad:
            raise TypeError(f"isotonic 模型列表第 {bad} 个元素没有 predict 方法")
        preds = [np.asarray(m.predict(p), dtype=np.float64) for m in model]
        out = np.mean(preds, axis=0)
    else:
        if not hasattr(model, "predict"):
            raise TypeError(
                f"isotonic 模型必须有 predict 方法，得到 {type(model).__name__}"
            )
        out = np.asarray(model.predict(p), dtype=np.float64)
    return np.clip(out, 0.0, 1.0)


def _stratified_kfold(y: np.ndarray, n_splits: int, seed: int):
    """分层 K 折切分（OOF 与 bagged 共用同一折划分与校验）。"""
    from sklearn.model_selection import StratifiedKFold

    if isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError(f"n_splits 必须 >= 2，得到 {n_splits!r}")
    counts = np.bincount(y, minlength=2)
    if int(counts.min()) < n_splits:
        raise ValueError(f"每类样本数 {counts.tolist()} 不足以做分层 {n_splits} 折 OOF")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def isotonic_oof_probs(
    prob_positive, labels, n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """分层 K 折 OOF isotonic 校准概率（每折只用其余折拟合，不用 test）。

    返回与输入等长的 OOF 校准概率；每类样本数必须 >= n_splits。
    """
    p, y = _validate_prob_labels(prob_positive, labels)
    oof = np.full(p.shape, np.nan, dtype=np.float64)
    for train_idx, held_idx in _stratified_kfold(y, n_splits, seed).split(
        p.reshape(-1, 1), y
    ):
        model = fit_isotonic(p[train_idx], y[train_idx])
        oof[held_idx] = apply_isotonic(model, p[held_idx])
    if np.isnan(oof).any():
        raise RuntimeError("OOF 校准存在未覆盖样本")
    return oof


def fit_isotonic_bagged(
    prob_positive, labels, n_splits: int = 5, seed: int = 42
) -> list:
    """按与 OOF 相同的分层折分别拟合 n_splits 个 isotonic 模型（bagging 降方差）。

    每个模型用一折的留出补集（train split）拟合；预测时由
    ``apply_isotonic`` 对列表逐模型 predict 取均值。只能在 validation 上
    拟合，禁止接触 test。
    """
    p, y = _validate_prob_labels(prob_positive, labels)
    models = []
    for train_idx, _held_idx in _stratified_kfold(y, n_splits, seed).split(
        p.reshape(-1, 1), y
    ):
        models.append(fit_isotonic(p[train_idx], y[train_idx]))
    return models


# ---------------------------------------------------------------- 重复分层交叉 isotonic

_REPEAT_SEED_STRIDE = 1009  # 第 i 次重复的派生种子：base_seed + i * 1009


def repeat_seed(base_seed: int, repeat_index: int) -> int:
    """派生第 ``repeat_index`` 次重复的分层折种子：``base_seed + repeat_index * 1009``。

    ``repeat_index=0`` 时返回 ``base_seed``，因此单次（repeats=1）行为与
    原有 ``seed`` 完全一致。
    """
    if isinstance(repeat_index, bool) or not isinstance(
        repeat_index, (int, np.integer)
    ):
        raise TypeError(f"repeat_index 必须为整数，得到 {repeat_index!r}")
    if repeat_index < 0:
        raise ValueError(f"repeat_index 必须 >= 0，得到 {repeat_index}")
    return int(base_seed) + int(repeat_index) * _REPEAT_SEED_STRIDE


def _validate_repeats(repeats) -> int:
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)):
        raise TypeError(f"repeats 必须为整数，得到 {repeats!r}")
    if repeats < 1:
        raise ValueError(f"repeats 必须 >= 1，得到 {repeats}")
    return int(repeats)


def isotonic_oof_probs_repeated(
    prob_positive, labels, n_splits: int = 5, seed: int = 42, repeats: int = 1
) -> list[np.ndarray]:
    """重复分层交叉 OOF：``repeats`` 组派生种子各计算一次 OOF 校准概率。

    第 i 次重复使用 ``repeat_seed(seed, i)`` 派生的分层折；返回长度
    ``repeats`` 的列表，每个元素与输入等长。``repeats=1`` 时等价于
    ``[isotonic_oof_probs(..., seed=seed)]``，原单次 OOF 口径不变。
    只能用 validation 计算，禁止接触 test。
    """
    repeats = _validate_repeats(repeats)
    return [
        isotonic_oof_probs(
            prob_positive, labels, n_splits=n_splits, seed=repeat_seed(seed, r)
        )
        for r in range(repeats)
    ]


def fit_isotonic_repeated(
    prob_positive, labels, n_splits: int = 5, seed: int = 42, repeats: int = 1
) -> list:
    """重复分层交叉 bagged isotonic：每组派生种子拟合 n_splits 个模型并合并。

    返回扁平模型列表，长度 ``repeats * n_splits``；预测由 ``apply_isotonic``
    对全部模型取均值（降低单组折划分的方差）。``repeats=1`` 时与
    ``fit_isotonic_bagged(..., seed=seed)`` 完全一致。只能在 validation 上
    拟合，禁止接触 test。
    """
    repeats = _validate_repeats(repeats)
    models = []
    for r in range(repeats):
        models.extend(
            fit_isotonic_bagged(
                prob_positive, labels, n_splits=n_splits, seed=repeat_seed(seed, r)
            )
        )
    return models


# ---------------------------------------------------------------- histogram 分箱校准


class HistogramCalibrator:
    """等宽直方图分箱校准器（Histogram Binning），与等宽箱 ECE 口径直接对齐。

    ``fit`` 用固定 [0,1] 等宽 ``n_bins`` 分箱（与
    ``metrics.expected_calibration_error`` 同一 bin 索引公式，``p=1`` 落最后
    一箱），每箱校准率为平滑后的正类率::

        rate_b = (pos_b + alpha * global_rate) / (count_b + alpha)

    空箱直接使用全局正类率；``alpha=0`` 时退化为各箱经验正类率（空箱仍为
    全局率）。``predict`` 按 p 所在 bin 返回校准率并 clip 到 [0,1]。
    接口与 IsotonicRegression 一致（``fit``/``predict``），可复用
    ``save_isotonic``/``load_isotonic``/``apply_isotonic``。
    只能在 validation 上拟合，禁止接触 test。
    """

    def __init__(self, n_bins: int = 15, alpha: float = 1.0):
        if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
            raise TypeError(f"n_bins 必须为整数，得到 {n_bins!r}")
        if n_bins < 1:
            raise ValueError(f"n_bins 必须 >= 1，得到 {n_bins}")
        if isinstance(alpha, bool) or not isinstance(
            alpha, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"alpha 必须为数值，得到 {alpha!r}")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError(f"alpha 必须为有限非负数，得到 {alpha}")
        self.n_bins = int(n_bins)
        self.alpha = float(alpha)
        self.bin_rates_: np.ndarray | None = None
        self.global_rate_: float | None = None

    def _bin_index(self, p: np.ndarray) -> np.ndarray:
        """与 metrics.expected_calibration_error 相同的等宽 bin 索引（p=1 落末箱）。"""
        return np.minimum((p * self.n_bins).astype(int), self.n_bins - 1)

    def fit(self, prob_positive, labels) -> HistogramCalibrator:
        p, y = _validate_prob_labels(prob_positive, labels)
        global_rate = float(y.mean())
        idx = self._bin_index(p)
        rates = np.full(self.n_bins, global_rate, dtype=np.float64)
        for b in range(self.n_bins):
            mask = idx == b
            count = int(mask.sum())
            if count > 0:
                rates[b] = (float(y[mask].sum()) + self.alpha * global_rate) / (
                    count + self.alpha
                )
        self.bin_rates_ = np.clip(rates, 0.0, 1.0)
        self.global_rate_ = global_rate
        return self

    def predict(self, prob_positive) -> np.ndarray:
        if self.bin_rates_ is None:
            raise ValueError("HistogramCalibrator 尚未 fit，无法 predict")
        p = np.asarray(prob_positive, dtype=np.float64).ravel()
        if p.size == 0:
            raise ValueError("prob_positive 为空")
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("prob_positive 必须位于 [0, 1]")
        return np.clip(self.bin_rates_[self._bin_index(p)], 0.0, 1.0)


def histogram_oof_probs(
    prob_positive,
    labels,
    n_splits: int = 5,
    seed: int = 42,
    alpha: float = 1.0,
    n_bins: int = 15,
) -> np.ndarray:
    """分层 K 折 OOF histogram 校准概率（与 isotonic OOF 同一折划分与校验）。

    每折只用其余折拟合 ``HistogramCalibrator(n_bins, alpha)``；返回与输入
    等长的 OOF 校准概率，每类样本数必须 >= n_splits。禁止接触 test。
    """
    p, y = _validate_prob_labels(prob_positive, labels)
    oof = np.full(p.shape, np.nan, dtype=np.float64)
    for train_idx, held_idx in _stratified_kfold(y, n_splits, seed).split(
        p.reshape(-1, 1), y
    ):
        model = HistogramCalibrator(n_bins=n_bins, alpha=alpha).fit(
            p[train_idx], y[train_idx]
        )
        oof[held_idx] = apply_isotonic(model, p[held_idx])
    if np.isnan(oof).any():
        raise RuntimeError("OOF 校准存在未覆盖样本")
    return oof


# ---------------------------------------------------------------- Platt 校准

_LOGIT_CLIP_EPS = 1e-6  # logit 转换前 clip 下界，防 p=0/1 产生无穷
_PLATT_LR_PARAMS = {"C": 10.0, "max_iter": 2000, "random_state": 13}


def _logit_clip(p: np.ndarray) -> np.ndarray:
    """正类概率的 logit 转换；先 clip 到 [1e-6, 1-1e-6] 防 0/1 产生无穷。"""
    q = np.clip(p, _LOGIT_CLIP_EPS, 1.0 - _LOGIT_CLIP_EPS)
    return np.log(q / (1.0 - q))


class PlattCalibrator:
    """Platt（logistic）概率校准器：logit 特征上的 LogisticRegression。

    ``fit`` 输入与 isotonic 相同的 ``prob_positive``/``labels``，内部先做
    logit 变换（p clip 到 [1e-6, 1-1e-6]）再拟合固定超参的
    ``LogisticRegression(C=10, max_iter=2000, random_state=13)``（一维特征）；
    ``predict`` 返回正类概率并 clip 到 [0,1]。``predict`` 语义与
    IsotonicRegression 一致，可直接用于 ``apply_isotonic`` 与
    ``save_isotonic``/``load_isotonic``。只能在 validation 上拟合，
    禁止接触 test。
    """

    def __init__(self, C: float = 10.0, max_iter: int = 2000, random_state: int = 13):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.lr_: Any = None  # 延迟创建的 LogisticRegression（fit 后存在）

    def fit(self, prob_positive, labels) -> PlattCalibrator:
        from sklearn.linear_model import LogisticRegression

        p, y = _validate_prob_labels(prob_positive, labels)
        z = _logit_clip(p).reshape(-1, 1)
        lr = LogisticRegression(
            C=self.C, max_iter=self.max_iter, random_state=self.random_state
        )
        lr.fit(z, y)
        self.lr_ = lr
        return self

    def predict(self, prob_positive) -> np.ndarray:
        if self.lr_ is None:
            raise ValueError("PlattCalibrator 尚未 fit，无法 predict")
        p = np.asarray(prob_positive, dtype=np.float64).ravel()
        if p.size == 0:
            raise ValueError("prob_positive 为空")
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("prob_positive 必须位于 [0, 1]")
        z = _logit_clip(p).reshape(-1, 1)
        proba = self.lr_.predict_proba(z)
        return np.clip(np.asarray(proba[:, 1], dtype=np.float64), 0.0, 1.0)


def fit_platt(prob_positive, labels) -> PlattCalibrator:
    """在 (prob_positive, labels) 上拟合 Platt 校准器（等价 ``.fit``）。

    只能在 validation 上拟合，禁止接触 test。
    """
    return PlattCalibrator().fit(prob_positive, labels)


def platt_oof_probs(
    prob_positive, labels, n_splits: int = 5, seed: int = 42
) -> np.ndarray:
    """分层 K 折 OOF Platt 校准概率（与 isotonic OOF 同一折划分与校验）。

    每折只用其余折拟合 ``fit_platt``；返回与输入等长的 OOF 校准概率，
    每类样本数必须 >= n_splits。禁止接触 test。
    """
    p, y = _validate_prob_labels(prob_positive, labels)
    oof = np.full(p.shape, np.nan, dtype=np.float64)
    for train_idx, held_idx in _stratified_kfold(y, n_splits, seed).split(
        p.reshape(-1, 1), y
    ):
        model = fit_platt(p[train_idx], y[train_idx])
        oof[held_idx] = apply_isotonic(model, p[held_idx])
    if np.isnan(oof).any():
        raise RuntimeError("OOF 校准存在未覆盖样本")
    return oof


# ---------------------------------------------------------------- 保方向置信度校准

_DIR_CONF_MIN = 0.5


def _validate_decision_threshold(threshold) -> float:
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"threshold 必须为数值，得到 {threshold!r}")
    t = float(threshold)
    if not np.isfinite(t) or not (0.0 < t < 1.0):
        raise ValueError(f"threshold 必须位于 (0,1)，得到 {threshold!r}")
    return t


class DirectionPreservingCalibrator:
    """保类别方向的置信度校准：只校准置信度，绝不改变阈值处的预测类别。

    ``fit(prob_positive, labels, threshold=0.5)``：``pred = p >= threshold``，
    置信度 ``confidence = max(p, 1-p)``，``correct = pred == labels``；用
    ``IsotonicRegression(out_of_bounds='clip', y_min=0.5, y_max=1.0)`` 拟合
    ``confidence -> 正确率``。

    ``calibrate(prob_positive, threshold=0.5)``：保持 ``pred`` 不变，
    ``cal_conf = max(model.predict(max(p, 1-p)), 0.5)``，据此重建
    ``p' = cal_conf（pred=1）或 1-cal_conf（pred=0）``。由于 cal_conf 恒在
    [0.5,1]，重建后的概率满足 ``p' >= 0.5 ⟺ pred == 1``——结构上绝不跨
    决策阈值，标签逐位不变。

    ``predict`` 等价于 ``calibrate``（threshold=0.5），``predict`` 语义与
    IsotonicRegression 一致，可直接用于 ``apply_isotonic`` 与
    ``save_isotonic``/``load_isotonic``。只能在 validation 上拟合，
    禁止接触 test。
    """

    def __init__(self):
        self.model_: Any = None  # 延迟创建的 IsotonicRegression（fit 后存在）

    def fit(self, prob_positive, labels, threshold: float = 0.5):
        from sklearn.isotonic import IsotonicRegression

        t = _validate_decision_threshold(threshold)
        p, y = _validate_prob_labels(prob_positive, labels)
        pred = (p >= t).astype(int)
        conf = np.maximum(p, 1.0 - p)
        correct = (pred == y).astype(np.float64)
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.5, y_max=1.0)
        model.fit(conf, correct)
        self.model_ = model
        return self

    def calibrate(self, prob_positive, threshold: float = 0.5) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("DirectionPreservingCalibrator 尚未 fit，无法 calibrate")
        t = _validate_decision_threshold(threshold)
        p = np.asarray(prob_positive, dtype=np.float64).ravel()
        if p.size == 0:
            raise ValueError("prob_positive 为空")
        if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValueError("prob_positive 必须位于 [0, 1]")
        pred = (p >= t).astype(int)
        conf = np.maximum(p, 1.0 - p)
        cal_conf = np.clip(
            np.maximum(
                np.asarray(self.model_.predict(conf), dtype=np.float64), _DIR_CONF_MIN
            ),
            _DIR_CONF_MIN,
            1.0,
        )
        # pred=0 行重建值必须严格低于 0.5（判类规则 p>=0.5 为正类）；
        # cal_conf 恰为 0.5 时把重建值压到 0.5 以下一位，保证零翻转。
        just_below = np.nextafter(0.5, 0.0)
        return np.where(pred == 1, cal_conf, np.minimum(1.0 - cal_conf, just_below))

    def predict(self, prob_positive) -> np.ndarray:
        """apply_isotonic 兼容入口：等价于 ``calibrate(prob_positive)``（0.5）。"""
        return self.calibrate(prob_positive)


def direction_oof_probs(
    prob_positive, labels, n_splits: int = 5, seed: int = 42, threshold: float = 0.5
) -> np.ndarray:
    """分层 K 折 OOF 保方向置信度校准概率（与 isotonic OOF 同一折划分）。

    每折只用其余折拟合 ``DirectionPreservingCalibrator``；返回与输入等长的
    OOF 校准概率，且逐条 ``(p >= threshold)`` 与校准前完全一致（零翻转）。
    每类样本数必须 >= n_splits。禁止接触 test。
    """
    t = _validate_decision_threshold(threshold)
    p, y = _validate_prob_labels(prob_positive, labels)
    oof = np.full(p.shape, np.nan, dtype=np.float64)
    for train_idx, held_idx in _stratified_kfold(y, n_splits, seed).split(
        p.reshape(-1, 1), y
    ):
        model = DirectionPreservingCalibrator().fit(
            p[train_idx], y[train_idx], threshold=t
        )
        oof[held_idx] = apply_isotonic(model, p[held_idx])
    if np.isnan(oof).any():
        raise RuntimeError("OOF 校准存在未覆盖样本")
    return oof


def save_isotonic(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_isotonic(path: str | Path):
    return joblib.load(path)
