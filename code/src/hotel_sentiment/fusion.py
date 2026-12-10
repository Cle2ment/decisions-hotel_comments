"""混合决策头：Laya 概率与 TF-IDF 基线概率的融合。

run config 可选 ``fusion`` 字段（缺省 = 不融合，行为与既有口径逐位一致）。
两种方法：

``weighted_probability``（加权概率融合）::

    "fusion": {
        "method": "weighted_probability",
        "laya_weight": 0.9,
        "baseline_weight": 0.1,
        "baseline_model": "artifacts/final/baseline/baseline_tfidf_logreg.joblib",
        "temperature": 0.8258714443187212
    }

``confidence_fallback``（低置信回退基线）::

    "fusion": {
        "method": "confidence_fallback",
        "laya_weight": 0.9,
        "baseline_weight": 0.1,
        "baseline_model": "artifacts/final/baseline/baseline_tfidf_logreg.joblib",
        "confidence_threshold": 0.9
    }

口径：
- 逐条复用 ``baseline.predict_proba_positive`` 计算 baseline 正类概率
  （不复制 TF-IDF 训练）；
- ``weighted_probability``：Laya 与 baseline 正类概率按权重加权平均；
- ``confidence_fallback``：Laya 置信度 ``max(p, 1-p)`` 低于
  ``confidence_threshold``（必须位于 (0,1)）时采用 baseline 正类概率，
  否则采用 Laya 正类概率；权重字段仍保留（metadata/兼容）但计算不依赖；
  空评论回退 confidence=0.5 自然低于阈值而走 baseline，符合回退语义；
- 可选 ``temperature``（有限正数）：对融合后的 ``[p, 1-p]`` 先取 log
  （clip 到 1e-12）得到 log 概率，再调用 ``calibration.apply_temperature``
  做最终校准（等价于 ``p^(1/T)`` 归一化）；缺省不改变融合概率；
- 可选概率校准：``calibration_method="isotonic"``（保序回归）、
  ``"histogram"``（等宽分箱）、``"platt"``（logistic）或
  ``"direction_isotonic"``（保方向置信度校准）+ ``calibration_model``
  （路径解析与 ``baseline_model`` 一致）指定 validation 上拟合的校准器；
  在每次 ``fuse_probs`` 输出（含可选温度缩放）后应用，空评论回退同样
  校准；缺省无校准器行为不变；
- ``baseline_model`` 相对路径基于仓库根解析，不硬编码本机绝对路径；
- fusion 存在时推理耗时必须包含 baseline 概率计算与校准（调用方在计时段内调用）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baseline import load_model, predict_proba_positive
from .calibration import apply_isotonic, apply_temperature, load_isotonic

#: 融合方法：正类概率加权平均（默认）。
FUSION_METHOD_WEIGHTED_PROBABILITY = "weighted_probability"

#: 融合方法：Laya 低置信样本回退 baseline 概率。
FUSION_METHOD_CONFIDENCE_FALLBACK = "confidence_fallback"

#: 全部合法融合方法。
FUSION_METHODS = (
    FUSION_METHOD_WEIGHTED_PROBABILITY,
    FUSION_METHOD_CONFIDENCE_FALLBACK,
)

#: 可选的融合后概率校准方法（isotonic / histogram / platt / direction_isotonic）。
CALIBRATION_METHOD_ISOTONIC = "isotonic"
CALIBRATION_METHOD_HISTOGRAM = "histogram"
CALIBRATION_METHOD_PLATT = "platt"
CALIBRATION_METHOD_DIRECTION = "direction_isotonic"
CALIBRATION_METHODS = (
    CALIBRATION_METHOD_ISOTONIC,
    CALIBRATION_METHOD_HISTOGRAM,
    CALIBRATION_METHOD_PLATT,
    CALIBRATION_METHOD_DIRECTION,
)

#: 校准器应用范围：all（全部融合输出，默认）或 fallback_only（仅回退行）。
CALIBRATION_SCOPE_ALL = "all"
CALIBRATION_SCOPE_FALLBACK_ONLY = "fallback_only"
CALIBRATION_SCOPES = (CALIBRATION_SCOPE_ALL, CALIBRATION_SCOPE_FALLBACK_ONLY)

#: fusion 配置允许的键（其余键报错，防止拼写漂移静默生效）。
FUSION_ALLOWED_KEYS = (
    "method",
    "laya_weight",
    "baseline_weight",
    "baseline_model",
    "temperature",
    "confidence_threshold",
    "calibration_method",
    "calibration_model",
    "calibration_scope",
)

#: 仓库根（code/src/hotel_sentiment/fusion.py 的上三级），相对 baseline 路径的基准。
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

#: 融合概率取 log 前的 clip 下界（apply_temperature 期望 logits，概率须先转 log 概率）。
_LOG_PROB_EPS = 1e-12


@dataclass(frozen=True)
class FusionConfig:
    """校验后的融合配置；``temperature=None`` 表示不做融合后校准。

    ``confidence_threshold`` 仅 ``confidence_fallback`` 方法使用（必填，
    (0,1) 数值）；``weighted_probability`` 下必须为 None。
    """

    method: str
    laya_weight: float
    baseline_weight: float
    baseline_model: str  # 配置原样路径（metadata 记录用）
    temperature: float | None = None
    confidence_threshold: float | None = None
    calibration_method: str | None = None  # "isotonic" / "histogram" / "platt"
    calibration_model: str | None = None  # 校准器路径（metadata 记录用）
    calibration_scope: str | None = None  # "all"（默认归一化）或 "fallback_only"


@dataclass(frozen=True)
class FusedBaseline:
    """运行期融合决策头：校验后的配置 + 已加载的 sklearn Pipeline + 可选校准器。"""

    config: FusionConfig
    pipeline: Any
    calibrator: Any = None


def _validate_weight(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"fusion.{name} 必须是 [0,1] 内的数值，得到 {value!r}")
    w = float(value)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(f"fusion.{name} 必须位于 [0,1]，得到 {value!r}")
    return w


def validate_fusion_config(run_config: dict) -> FusionConfig | None:
    """从 run config 读取并校验 ``fusion`` 字段；缺省返回 None（不融合）。

    非法结构、未知键、非法 method/权重/路径/温度直接报错，不静默忽略。
    """
    raw = run_config.get("fusion")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(f"fusion 必须是对象，得到 {type(raw).__name__}")
    unknown = set(raw) - set(FUSION_ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"fusion 含未知键 {sorted(unknown)}，只允许 {list(FUSION_ALLOWED_KEYS)}"
        )
    method = raw.get("method")
    if method not in FUSION_METHODS:
        raise ValueError(
            f"fusion.method 只支持 {list(FUSION_METHODS)}，得到 {method!r}"
        )
    if "laya_weight" not in raw or "baseline_weight" not in raw:
        raise ValueError("fusion 必须同时给出 laya_weight 与 baseline_weight")
    laya_weight = _validate_weight(raw["laya_weight"], "laya_weight")
    baseline_weight = _validate_weight(raw["baseline_weight"], "baseline_weight")
    if laya_weight + baseline_weight <= 0.0:
        raise ValueError("fusion.laya_weight 与 baseline_weight 之和必须大于 0")
    baseline_model = raw.get("baseline_model")
    if not isinstance(baseline_model, str) or not baseline_model.strip():
        raise ValueError(
            f"fusion.baseline_model 必须是非空路径字符串，得到 {baseline_model!r}"
        )
    temperature = raw.get("temperature")
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"fusion.temperature 必须是有限正数，得到 {temperature!r}")
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"fusion.temperature 必须为有限正数，得到 {temperature!r}")
    confidence_threshold = raw.get("confidence_threshold")
    if method == FUSION_METHOD_CONFIDENCE_FALLBACK:
        if confidence_threshold is None:
            raise ValueError(
                "confidence_fallback 必须给出 confidence_threshold（(0,1) 数值）"
            )
        if isinstance(confidence_threshold, bool) or not isinstance(
            confidence_threshold, (int, float)
        ):
            raise TypeError(
                f"fusion.confidence_threshold 必须是 (0,1) 内的数值，"
                f"得到 {confidence_threshold!r}"
            )
        confidence_threshold = float(confidence_threshold)
        if not math.isfinite(confidence_threshold) or not (
            0.0 < confidence_threshold < 1.0
        ):
            raise ValueError(
                f"fusion.confidence_threshold 必须位于 (0,1)，"
                f"得到 {confidence_threshold!r}"
            )
    elif confidence_threshold is not None:
        raise ValueError(
            f"fusion.confidence_threshold 仅 confidence_fallback 方法支持，"
            f"{method!r} 不接受该字段"
        )
    calibration_method = raw.get("calibration_method")
    calibration_model = raw.get("calibration_model")
    if calibration_method is not None:
        if calibration_method not in CALIBRATION_METHODS:
            raise ValueError(
                f"fusion.calibration_method 只支持 {list(CALIBRATION_METHODS)}，"
                f"得到 {calibration_method!r}"
            )
        if not isinstance(calibration_model, str) or not calibration_model.strip():
            raise ValueError(
                f"fusion.calibration_method={calibration_method!r} 需要非空 "
                f"calibration_model 路径，得到 {calibration_model!r}"
            )
    elif calibration_model is not None:
        raise ValueError("fusion.calibration_model 必须与 calibration_method 一起给出")
    calibration_scope = raw.get("calibration_scope")
    if calibration_scope is not None:
        if calibration_method is None:
            raise ValueError(
                "fusion.calibration_scope 必须与 calibration_method 一起给出"
            )
        if (
            not isinstance(calibration_scope, str)
            or calibration_scope not in CALIBRATION_SCOPES
        ):
            raise ValueError(
                f"fusion.calibration_scope 只支持 {list(CALIBRATION_SCOPES)}，"
                f"得到 {calibration_scope!r}"
            )
        if (
            calibration_scope == CALIBRATION_SCOPE_FALLBACK_ONLY
            and method != FUSION_METHOD_CONFIDENCE_FALLBACK
        ):
            raise ValueError(
                "fusion.calibration_scope='fallback_only' 需要 method="
                f"'{FUSION_METHOD_CONFIDENCE_FALLBACK}'（需按置信度定位回退行），"
                f"得到 method={method!r}"
            )
    elif calibration_method is not None:
        calibration_scope = CALIBRATION_SCOPE_ALL  # 默认范围：全部输出
    return FusionConfig(
        method=method,
        laya_weight=laya_weight,
        baseline_weight=baseline_weight,
        baseline_model=baseline_model,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
        calibration_method=calibration_method,
        calibration_model=calibration_model,
        calibration_scope=calibration_scope,
    )


def resolve_baseline_path(
    baseline_model: str, repo_root: str | Path | None = None
) -> Path:
    """把配置中的 baseline 路径解析为绝对路径；相对路径基于仓库根。"""
    p = Path(baseline_model)
    if not p.is_absolute():
        p = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
        p = p / baseline_model
    return p


def load_fusion_baseline(
    config: FusionConfig, repo_root: str | Path | None = None
) -> Any:
    """按配置加载已保存的 TF-IDF Logistic 基线（joblib）；文件缺失报错。"""
    path = resolve_baseline_path(config.baseline_model, repo_root)
    if not path.exists():
        raise FileNotFoundError(f"fusion.baseline_model 不存在: {path}")
    return load_model(path)


def load_fused_baseline(
    run_config: dict, repo_root: str | Path | None = None
) -> FusedBaseline | None:
    """一步完成校验 + 加载（baseline 与可选校准器）；无 fusion 配置时返回 None。"""
    config = validate_fusion_config(run_config)
    if config is None:
        return None
    calibrator = None
    if config.calibration_method is not None:
        if config.calibration_model is None:  # 校验已保证，防御式收窄类型
            raise ValueError(f"{config.calibration_method} 校准缺少 calibration_model")
        calib_path = resolve_baseline_path(config.calibration_model, repo_root)
        if not calib_path.exists():
            raise FileNotFoundError(f"fusion.calibration_model 不存在: {calib_path}")
        # joblib 反序列化：isotonic 与 histogram 校准器同一加载路径
        calibrator = load_isotonic(calib_path)
    return FusedBaseline(
        config=config,
        pipeline=load_fusion_baseline(config, repo_root),
        calibrator=calibrator,
    )


def fusion_metadata(config: FusionConfig | None) -> dict[str, Any] | None:
    """写入 metrics/summary 的 fusion 记录；无融合时为 None。"""
    if config is None:
        return None
    return {
        "method": config.method,
        "laya_weight": config.laya_weight,
        "baseline_weight": config.baseline_weight,
        "baseline_model": config.baseline_model,
        "temperature": config.temperature,
        "confidence_threshold": config.confidence_threshold,
        "calibration_method": config.calibration_method,
        "calibration_model": config.calibration_model,
        "calibration_scope": config.calibration_scope,
    }


def baseline_prob_positive(pipeline: Any, reviews: list[str]) -> np.ndarray:
    """逐条 baseline 正类概率（复用 baseline 模块，不复制 TF-IDF 实现）。"""
    return predict_proba_positive(pipeline, reviews)


def fuse_probs(
    probs_laya: np.ndarray,
    prob_baseline: np.ndarray,
    config: FusionConfig,
    calibrator: Any = None,
) -> np.ndarray:
    """按配置融合 Laya (N,2) 概率与 baseline (N,) 正类概率，返回 (N,2)。

    - ``weighted_probability``：``p = w_laya * p_laya + w_baseline * p_baseline``；
    - ``confidence_fallback``：Laya 置信度 ``max(p, 1-p)`` 严格小于
      ``confidence_threshold`` 的样本采用 baseline 正类概率，其余（含恰好
      等于阈值）采用 Laya 正类概率；权重不参与计算。

    配置含 ``temperature`` 时先对 ``[p, 1-p]`` 取 log（clip 到 1e-12）
    再套用 ``calibration.apply_temperature``（该函数期望 logits，直接传
    概率会把分布错误地压向 0.5）；随后若给出 ``calibrator``（isotonic /
    histogram / platt / direction_isotonic，与 ``load_fused_baseline``
    加载的一致），按 ``calibration_scope`` 应用：``all``（默认）对全部输出
    正类概率校准，``fallback_only`` 仅对 confidence_fallback 模式下回退到
    baseline 的行（Laya 置信度 < 阈值）校准，其余行保持 Laya 原概率。
    缺省无校准器行为不变。
    """
    p_laya = np.asarray(probs_laya, dtype=np.float64)
    if p_laya.ndim != 2 or p_laya.shape[-1] != 2:
        raise ValueError(f"probs_laya 形状应为 (N,2)，得到 {p_laya.shape}")
    p_base = np.asarray(prob_baseline, dtype=np.float64).ravel()
    if p_base.shape[0] != p_laya.shape[0]:
        raise ValueError(
            f"prob_baseline 长度 {p_base.shape[0]} 与 Laya 行数 {p_laya.shape[0]} 不一致"
        )
    if np.any((p_base < 0.0) | (p_base > 1.0)):
        raise ValueError("prob_baseline 必须位于 [0, 1]")
    if config.method == FUSION_METHOD_CONFIDENCE_FALLBACK:
        if config.confidence_threshold is None:
            raise ValueError("confidence_fallback 缺少 confidence_threshold")
        confidence = np.maximum(p_laya[:, 0], 1.0 - p_laya[:, 0])
        use_baseline = confidence < config.confidence_threshold
        fused_pos = np.where(use_baseline, p_base, p_laya[:, 0])
    else:
        fused_pos = config.laya_weight * p_laya[:, 0] + config.baseline_weight * p_base
    pair = np.stack([fused_pos, 1.0 - fused_pos], axis=-1)
    if config.temperature is not None:
        # apply_temperature 期望 logits：概率先取 log（clip 防 -inf），
        # softmax(log(p)/T) 即 p^(1/T) 归一化，T<1 时提高置信度。
        log_pair = np.log(np.clip(pair, _LOG_PROB_EPS, None))
        pair = apply_temperature(log_pair, config.temperature)
    if calibrator is not None:
        # 校准器在全部融合/温度缩放之后应用；空评论回退同样经过此路径
        if config.calibration_scope == CALIBRATION_SCOPE_FALLBACK_ONLY:
            # 仅校准回退到 baseline 的行（该行融合输出恰为 baseline 概率）；
            # 其余行保持融合概率（即 Laya 原概率）不变
            if (
                config.method != FUSION_METHOD_CONFIDENCE_FALLBACK
                or config.confidence_threshold is None
            ):  # 配置校验已保证，防御式检查
                raise ValueError(
                    "calibration_scope='fallback_only' 需要 confidence_fallback "
                    "方法与 confidence_threshold"
                )
            confidence = np.maximum(p_laya[:, 0], 1.0 - p_laya[:, 0])
            fallback_mask = confidence < config.confidence_threshold
            pos = pair[:, 0].copy()
            if fallback_mask.any():
                pos[fallback_mask] = apply_isotonic(calibrator, pair[fallback_mask, 0])
            pair = np.stack([pos, 1.0 - pos], axis=-1)
        else:
            # scope=all（默认）：全部行校准，旧行为不变
            pos = apply_isotonic(calibrator, pair[:, 0])
            pair = np.stack([pos, 1.0 - pos], axis=-1)
    return pair
