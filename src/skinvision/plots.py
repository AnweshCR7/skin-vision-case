"""Small matplotlib helpers so each notebook cell shows one chart."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skinvision.config import DX_CLASSES
from skinvision.metrics import OperatingPoint

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
RED = "#E45756"

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def visible_blanks(series: pd.Series) -> pd.Series:
    """Show blank and missing cells as ``(blank)`` so they get their own bar.

    Args:
        series: A raw or cleaned column.

    Returns:
        The values as text, with blanks labelled.
    """
    text = series.fillna("").astype(str).str.strip()
    return text.where(text != "", "(blank)")


def barh(counts: pd.Series, title: str, axis: plt.Axes | None = None, xlabel: str = "") -> plt.Axes:
    """Horizontal bar chart, largest bar on top.

    Args:
        counts: Index is the category, values are counts.
        title: What the chart shows.
        axis: Axes to draw on. A new figure is created when omitted.
        xlabel: What the bar length means.

    Returns:
        The axes.
    """
    ordered = counts.sort_values()
    if axis is None:
        _, axis = plt.subplots(figsize=(8, max(2.4, 0.32 * len(ordered))))
    axis.barh(ordered.index.astype(str), ordered.to_numpy(), color=BLUE)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    return axis


def bar_with_shares(counts: pd.Series, title: str, axis: plt.Axes) -> None:
    """Vertical bars labelled with each bar's share of the total.

    Args:
        counts: Index is the category, values are counts.
        title: What the chart shows.
        axis: Axes to draw on.
    """
    bars = axis.bar(counts.index.astype(str), counts.to_numpy(), color=BLUE)
    total = counts.sum()
    for bar, value in zip(bars, counts.to_numpy()):
        axis.annotate(
            f"{value / total:.0%}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.set_ylim(0, counts.max() * 1.18)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=30)


def compare_rules(points: dict[str, OperatingPoint], title: str, axis: plt.Axes) -> None:
    """Grouped bars of sensitivity, specificity, and accuracy for several rules.

    Args:
        points: Rule name to operating point. Order sets the bar order.
        title: Panel title.
        axis: Axes to draw on.
    """
    metrics = ["sensitivity", "specificity", "accuracy"]
    colors = [BLUE, RED, ORANGE, GREEN]
    width = 0.8 / len(points)
    positions = np.arange(len(metrics))
    for index, (name, point) in enumerate(points.items()):
        values = [getattr(point, metric) for metric in metrics]
        offset = (index - (len(points) - 1) / 2) * width
        bars = axis.bar(positions + offset, values, width, label=name, color=colors[index])
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.0%}",
                (bar.get_x() + bar.get_width() / 2, value),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axis.set_xticks(positions, [metric.capitalize() for metric in metrics])
    axis.set_ylim(0, 1.18)
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axis.set_title(title)
    axis.legend(frameon=False, fontsize=8)


def split_shares(lesions: pd.DataFrame, column: str, title: str, order: list[str] | None = None) -> pd.DataFrame:
    """Plot the share of each category in train, val, and test.

    Args:
        lesions: Lesion table with a ``split`` column.
        column: Column to compare across splits.
        title: Chart title.
        order: Category order. Most common first when omitted.

    Returns:
        The share table, categories by split.
    """
    counts = pd.crosstab(lesions[column], lesions["split"]).reindex(columns=["train", "val", "test"])
    order = order or counts.sum(axis=1).sort_values(ascending=False).index.tolist()
    shares = counts.reindex(order, fill_value=0)
    shares = shares / shares.sum()
    axis = shares.plot.bar(figsize=(9, 3.8), color=[BLUE, ORANGE, GREEN], width=0.82)
    axis.set_ylabel("Share of lesions")
    axis.set_xlabel("")
    axis.set_title(title)
    axis.legend(title="split", frameon=False)
    plt.tight_layout()
    plt.show()
    return shares


def confusion(matrix: np.ndarray, title: str) -> None:
    """Draw a seven-class confusion matrix with counts in each cell.

    Args:
        matrix: Counts in ``DX_CLASSES`` order, true diagnosis by row.
        title: Chart title.
    """
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    axis.imshow(matrix, cmap="Blues")
    labels = list(DX_CLASSES)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted diagnosis")
    axis.set_ylabel("True diagnosis")
    axis.set_title(title)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > matrix.max() / 2 else "black"
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center", color=color, fontsize=8)
    figure.tight_layout()
    plt.show()
