"""Headless, report-ready plots for experiment artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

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


def _save(fig: Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    fig.clear()
    return path


def _axes(fig: Figure):
    ax = fig.add_subplot()
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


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
