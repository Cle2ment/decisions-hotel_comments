"""Headless, report-ready plots for experiment artifacts.

报告统计图（build_report_stats.py / analyze_error_mechanism.py）共用一套
集中定义的样式常量与导出/对齐 helper（见 "报告图统一样式" 区块）：
- 白底、去顶右边框、浅灰网格；
- 统一低饱和调色板与模型/变体固定配色；
- PNG（600 dpi 位图预览）+ PDF（fonttype 42 可编辑矢量）双格式导出；
- 多面板图在导出前强制执行 render-time panel alignment gate
  （nature-figure 的 audit_panel_alignment），JSON/overlay 落盘 QA 目录。
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

_BLUE = "#2563EB"
_ORANGE = "#EA580C"
_GREEN = "#059669"
_GRID = "#E5E7EB"


# ---------------------------------------------------------------------------
# 报告图统一样式
# ---------------------------------------------------------------------------

#: nature-figure skill 脚本目录（可用环境变量覆盖；缺失时对齐 gate 记为不可用）。
NATURE_FIGURE_SCRIPTS_ENV = "NATURE_FIGURE_SCRIPTS"
NATURE_FIGURE_SCRIPTS_DEFAULT = (
    Path.home() / ".agents" / "skills" / "nature-figure" / "scripts"
)

REPORT_FONT_STACK = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]

#: 报告统计图 rcParams：可编辑文本（pdf.fonttype 42 / svg.fonttype none）、
#: 统一字号层级（正文 10 / 轴标题 10.5 / 面板标题 11.5 / 刻度 9.5 / 图例 9）。
REPORT_RCPARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": list(REPORT_FONT_STACK),
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 12.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

#: 低饱和学术调色板：一个信号族（蓝）+ 方向/对照族（橙/绿/红）+ 中性灰。
REPORT_COLORS: dict[str, str] = {
    "blue": "#2563EB",
    "orange": "#EA580C",
    "green": "#059669",
    "red": "#DC2626",
    "gray": "#6B7280",
    "grid": "#E5E7EB",
    "ink": "#111827",
    "gap": "#FCA5A5",
}

#: 三模型固定配色（跨面板一致）；显示名保留约定写法，不做 .title()。
MODEL_COLORS: dict[str, str] = {
    "fusion": REPORT_COLORS["blue"],
    "laya_j": REPORT_COLORS["orange"],
    "baseline": REPORT_COLORS["green"],
}
MODEL_LABELS: dict[str, str] = {
    "fusion": "融合",
    "laya_j": "纯Laya",
    "baseline": "Baseline",
}

#: clause occlusion 四变体固定配色；同面板内两种变体另用圆/方标记双重编码，
#: 避免红/绿成为唯一区分通道。
VARIANT_COLORS: dict[str, str] = {
    "drop_positive": REPORT_COLORS["blue"],
    "drop_adversative_tail": REPORT_COLORS["orange"],
    "keep_positive_only": REPORT_COLORS["green"],
    "keep_adversative_tail_only": REPORT_COLORS["red"],
}
VARIANT_MARKERS: dict[str, str] = {
    "drop_positive": "o",
    "drop_adversative_tail": "s",
    "keep_positive_only": "o",
    "keep_adversative_tail_only": "s",
}
VARIANT_LABELS: dict[str, str] = {
    "original": "原文",
    "drop_positive": "删正向分句",
    "drop_adversative_tail": "删转折末段",
    "keep_positive_only": "仅留正向分句",
    "keep_adversative_tail_only": "仅留末段",
}


def apply_report_style() -> None:
    """应用报告统计图统一 rcParams（幂等）。"""
    # matplotlib 的 RcParams stub 把 update 的值类型限定为受限联合，
    # dict[str, Any] 在静态检查下不匹配；运行时是官方文档用法。
    matplotlib.rcParams.update(REPORT_RCPARAMS)  # ty: ignore[no-matching-overload]


def style_axes(ax, *, grid_axis: str = "both"):
    """白底浅灰网格 + 去顶/右边框的统一坐标轴风格。"""
    ax.grid(axis=grid_axis, color=REPORT_COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def add_panel_label(ax, letter: str, *, fontsize: float = 11.0) -> None:
    """面板左上角加粗小写字母标签（a/b/c…）。

    仅为向后兼容保留；报告图请用 ``place_panel_labels``（固定物理偏移，
    跨不等宽面板仍保持标签锚点对齐，可通过 alignment gate 的 shared-boundary
    检查）。
    """
    ax.text(
        -0.09,
        1.06,
        letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        ha="right",
        va="bottom",
        clip_on=False,
    )


def place_panel_labels(
    fig: Figure,
    label_map: Mapping[Any, str],
    *,
    dx_pt: float = -18.0,
    dy_pt: float = 7.0,
    fontsize: float = 11.0,
) -> None:
    """在 constrained layout 定型后放置面板标签（固定物理点偏移）。

    标签锚点 = 面板左上角 + (dx_pt, dy_pt)（points），因此同一列（共享左边界）
    的面板无论宽度如何，标签 x 锚点物理对齐；同一行面板同理 y 对齐。
    Text 不参与 constrained layout 计算，先 draw 定型、再放标签、
    alignment gate 内部二次 draw 几何不变。
    """
    fig.canvas.draw()
    fig_w_pt = float(fig.get_size_inches()[0]) * 72.0
    fig_h_pt = float(fig.get_size_inches()[1]) * 72.0
    for ax, letter in label_map.items():
        pos = ax.get_position(original=False)
        width_pt = max((pos.x1 - pos.x0) * fig_w_pt, 1e-6)
        height_pt = max((pos.y1 - pos.y0) * fig_h_pt, 1e-6)
        ax.text(
            dx_pt / width_pt,
            1.0 + dy_pt / height_pt,
            letter,
            transform=ax.transAxes,
            fontsize=fontsize,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )


def save_report_figure(
    fig: Figure,
    out_base: str | Path,
    *,
    dpi: int = 600,
    svg: bool = False,
) -> list[Path]:
    """导出报告图：.png（位图，默认 dpi=600）+ .pdf（矢量、可编辑文本），可选 .svg。

    ``out_base`` 不带扩展名：PNG 写 ``<out_base>.png``，PDF 写 ``<out_base>.pdf``，
    ``svg=True`` 时另写 ``<out_base>.svg``。返回实际写入路径（按写入顺序）。
    """
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")
    fig.savefig(
        png_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.06
    )
    written = [png_path]
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    written.append(pdf_path)
    if svg:
        svg_path = base.with_suffix(".svg")
        fig.savefig(svg_path, facecolor="white", bbox_inches="tight", pad_inches=0.06)
        written.append(svg_path)
    return written


def run_panel_alignment_gate(
    fig: Figure,
    json_out: str | Path,
    overlay_svg: str | Path | None = None,
    *,
    strict: bool = True,
) -> dict[str, object]:
    """对多面板图执行 render-time panel alignment gate（1.5 pt 容差）。

    返回审计报告 dict；skill 脚本不可用时返回 ``{"status": "unavailable", ...}``
    （调用方不得据此宣称对齐通过）；strict=True 且发现 FIX/NOT AUDITABLE 时
    抛出异常，阻断导出。
    """
    base = Path(
        os.environ.get(NATURE_FIGURE_SCRIPTS_ENV, str(NATURE_FIGURE_SCRIPTS_DEFAULT))
    )
    if not (base / "audit_panel_alignment.py").exists():
        return {
            "status": "unavailable",
            "reason": f"audit_panel_alignment.py not found under {base}",
        }
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    from audit_panel_alignment import (  # ty: ignore[import-not-found]
        require_matplotlib_panel_alignment,
    )

    return require_matplotlib_panel_alignment(
        fig,
        json_out=str(json_out),
        overlay_svg=str(overlay_svg) if overlay_svg is not None else None,
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=strict,
    )


def _save(fig: Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.clear()
    return path


def _axes(fig: Figure):
    ax = fig.add_subplot()
    return style_axes(ax, grid_axis="y")


def plot_training_history(
    history: Sequence[Mapping[str, float]], output_path: str | Path
) -> Path:
    """Plot epoch-level training loss and optional validation loss."""
    if not history:
        raise ValueError("training history is empty")
    epochs = [int(row["epoch"]) for row in history]
    fig = Figure(figsize=(7.2, 4.2))
    ax = _axes(fig)
    ax.plot(
        epochs,
        [row["train_loss"] for row in history],
        marker="o",
        color=_BLUE,
        label="训练损失",
    )
    if "validation_loss" in history[0]:
        ax.plot(
            epochs,
            [row["validation_loss"] for row in history],
            marker="o",
            color=_ORANGE,
            label="验证损失",
        )
    ax.set(title="决策头训练过程", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.set_xticks(epochs)
    ax.legend(frameon=False)
    return _save(fig, output_path)


def plot_confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], output_path: str | Path
) -> Path:
    """Plot a binary confusion matrix with negative class first."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must have the same non-zero length")
    matrix = [[0, 0], [0, 0]]
    for truth, prediction in zip(y_true, y_pred, strict=True):
        matrix[int(truth)][int(prediction)] += 1
    fig = Figure(figsize=(5.2, 4.6))
    ax = fig.add_subplot()
    image = ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                str(matrix[row][column]),
                ha="center",
                va="center",
                fontsize=14,
                color="white"
                if matrix[row][column] > max(map(max, matrix)) / 2
                else "black",
            )
    ax.set(
        title="测试集混淆矩阵",
        xlabel="预测类别",
        ylabel="真实类别",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["负向 (0)", "正向 (1)"],
        yticklabels=["负向 (0)", "正向 (1)"],
    )
    fig.colorbar(image, ax=ax, shrink=0.8)
    return _save(fig, output_path)


def plot_reliability_diagram(
    y_true: Sequence[int],
    y_prob_positive: Sequence[float],
    output_path: str | Path,
    bins: int = 15,
) -> Path:
    """Plot confidence against observed accuracy using equal-width bins."""
    if len(y_true) != len(y_prob_positive) or not y_true:
        raise ValueError("inputs must have the same non-zero length")
    counts = [0] * bins
    confidence_sums = [0.0] * bins
    correct_sums = [0] * bins
    for truth, probability in zip(y_true, y_prob_positive, strict=True):
        prediction = int(probability >= 0.5)
        confidence = max(probability, 1.0 - probability)
        index = min(int(confidence * bins), bins - 1)
        counts[index] += 1
        confidence_sums[index] += confidence
        correct_sums[index] += int(prediction == truth)
    centers = [(index + 0.5) / bins for index in range(bins)]
    accuracies = [
        correct_sums[i] / counts[i] if counts[i] else 0.0 for i in range(bins)
    ]
    fig = Figure(figsize=(7.2, 4.4))
    ax = _axes(fig)
    ax.bar(
        centers,
        accuracies,
        width=1 / bins,
        alpha=0.75,
        color=_BLUE,
        edgecolor="white",
        label="分箱准确率",
    )
    ax.plot([0.5, 1.0], [0.5, 1.0], linestyle="--", color=_ORANGE, label="理想校准")
    ax.set(
        title="置信度可靠性图（15 个等宽分箱）",
        xlabel="预测类别置信度",
        ylabel="实际准确率",
        xlim=[0.5, 1.0],
        ylim=[0.0, 1.0],
    )
    ax.legend(frameon=False)
    return _save(fig, output_path)


def plot_metric_comparison(
    results: Mapping[str, Mapping[str, float]], output_path: str | Path
) -> Path:
    """Compare models on the required unitless metrics."""
    if not results:
        raise ValueError("results are empty")
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("ece", "ECE（越低越好）"),
    ]
    names = list(results)
    width = 0.8 / len(names)
    x = list(range(len(metrics)))
    colors = [_BLUE, _ORANGE, _GREEN, "#7C3AED"]
    fig = Figure(figsize=(7.6, 4.5))
    ax = _axes(fig)
    for model_index, name in enumerate(names):
        positions = [value - 0.4 + width / 2 + model_index * width for value in x]
        values = [results[name][key] for key, _ in metrics]
        ax.bar(
            positions,
            values,
            width=width,
            label=name,
            color=colors[model_index % len(colors)],
        )
    ax.set(
        title="统一测试集指标对比",
        ylabel="指标值",
        ylim=[0.0, 1.05],
        xticks=x,
        xticklabels=[label for _, label in metrics],
    )
    ax.legend(frameon=False, ncol=min(len(names), 2))
    return _save(fig, output_path)
