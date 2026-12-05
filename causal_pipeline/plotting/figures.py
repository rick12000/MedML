"""Publication figures for causal estimates, diagnostics, and evaluation curves."""

from __future__ import annotations

import logging
import zlib
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from causal_pipeline.core.config import ArbitraryTypesModel
from causal_pipeline.core.utils import save_figure

logger = logging.getLogger(__name__)

# Okabe-Ito colors stay distinct for common color-vision deficiencies and in print.
SERIES_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
    "#F0E442",
)
# Nature Publishing Group palette for the overlap and balance diagnostics.
DIAGNOSTIC_COLORS = (
    "#3C5488",
    "#E64B35",
    "#00A087",
    "#4DBBD5",
    "#8491B4",
    "#F39B7F",
    "#91D1C2",
    "#7E6148",
)
LINE_STYLES = ("solid", "dashed", "dotted", "dashdot")
MARKERS = ("o", "s", "D", "^", "v", "P", "X", "h")
INK = "#1B1B1B"
REFERENCE_COLOR = "#6B6B6B"
REFERENCE_LINESTYLE = (0, (2.2, 1.8))
SINGLE_COLUMN_WIDTH = 3.54
PANEL_HEIGHT = 2.65
EFFECT_FIGURE_WIDTH = 6.10
FOREST_ROW_INCHES = 0.34
FOREST_PANEL_PAD = 0.85
AXIS_PAD_FRACTION = 0.08
LINE_WIDTH = 1.05
REFERENCE_LINEWIDTH = 0.7
SPINE_WIDTH = 0.6
TICK_LENGTH = 3.0
MARKER_SIZE = 4.8
ERROR_LINE_WIDTH = 0.8
ERROR_CAP_SIZE = 2.2
BAR_HEIGHT = 0.62
AXIS_LABEL_SIZE = 8.0
TICK_LABEL_SIZE = 7.5
METRIC_TABLE_FONT_SIZE = 7.5
PANEL_LABEL_SIZE = 9.0
LEGEND_FONT_SIZE = 7.5
# One type scale for the diagnostic figures (overlap, balance, selection, hourly counts).
# Sizes are points on figures about 4.5 to 7 inches wide, so they stay legible when a page is
# zoomed out. Every diagnostic figure uses this scale, so text sizes relate consistently to
# each other and to the markers and lines.
DIAGNOSTIC_LABEL_SIZE = 11.0
DIAGNOSTIC_TICK_SIZE = 10.0
DIAGNOSTIC_TITLE_SIZE = 13.0
DIAGNOSTIC_LEGEND_SIZE = 10.0
DIAGNOSTIC_ANNOTATION_SIZE = 9.25
DIAGNOSTIC_PANEL_LETTER_SIZE = 13.0
DIAGNOSTIC_MARKER_AREA = 60.0
DIAGNOSTIC_TICK_LENGTH = 3.5
# Vertical rhythm, in inches. A title sits DIAGNOSTIC_TITLE_PAD_INCHES above its axes baseline.
# Below the axes: tick labels, then the x label, then a gap, then the legend, then a gap, then
# any sample-size boxes. The two gaps are equal so the stack reads evenly.
DIAGNOSTIC_TITLE_PAD_INCHES = 0.35
DIAGNOSTIC_TITLE_BAND_INCHES = DIAGNOSTIC_TITLE_PAD_INCHES + 0.19
DIAGNOSTIC_TICK_BAND_INCHES = 0.37
DIAGNOSTIC_XLABEL_BAND_INCHES = 0.25
DIAGNOSTIC_STACK_GAP_INCHES = 0.28
DIAGNOSTIC_LEGEND_BAND_INCHES = 0.28
DIAGNOSTIC_PANEL_GAP_INCHES = 0.35
P_VALUE_FLOOR = 0.001
P_VALUE_TABLE_FLOOR = 0.01
SIGNIFICANCE_ALPHA = 0.05
SIGNIFICANT_HIGHLIGHT_BAND = "#E9F2F6"
STATISTIC_SCIENTIFIC_FLOOR = 0.001
STATISTIC_SCIENTIFIC_CEILING = 1000.0
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
PUBLICATION_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": AXIS_LABEL_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "axes.titlesize": AXIS_LABEL_SIZE,
    "axes.linewidth": SPINE_WIDTH,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.unicode_minus": False,
    "axes.grid": False,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": SPINE_WIDTH,
    "ytick.major.width": SPINE_WIDTH,
    "xtick.major.size": TICK_LENGTH,
    "ytick.major.size": TICK_LENGTH,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": LEGEND_FONT_SIZE,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": INK,
}

ESTIMATOR_LABELS = {
    "ipw": "IPW",
    "aipw": "AIPW",
    "tmle": "TMLE",
    "dml_irm": "DML-IRM",
    "dml_plr": "DML-PLR",
    "dml_apos": "DML-APOS",
    "s_learner": "S-learner",
    "t_learner": "T-learner",
    "x_learner": "X-learner",
    "r_learner": "R-learner",
    "dr_learner": "DR-learner",
    "causal_forest": "Causal forest",
    "tarnet": "TARNet",
    "cfrnet": "CFRNet",
    "dragonnet": "Dragonnet",
}


class SeriesStyle(ArbitraryTypesModel):
    color: str
    marker: str
    linestyle: str


class RankingSeries(ArbitraryTypesModel):
    estimator_id: str
    toc_fraction: np.ndarray
    toc_value: np.ndarray
    autoc: float
    autoc_p_value: float
    qini: float
    qini_p_value: float


class CalibrationSeries(ArbitraryTypesModel):
    estimator_id: str
    predicted: np.ndarray
    observed: np.ndarray
    eceth: float


@contextmanager
def publication_style() -> Iterator[None]:
    with plt.rc_context(PUBLICATION_RC):
        yield


def display_estimator(estimator_id: str) -> str:
    if estimator_id in ESTIMATOR_LABELS:
        return ESTIMATOR_LABELS[estimator_id]
    return estimator_id.replace("_", " ")


def display_contrast(contrast: str) -> str:
    return contrast.replace("_", " ")


def text_width(text: str, fontsize: float, fontweight: str = "normal") -> float:
    """Rendered width in inches under the active rc settings."""
    scratch = Figure()
    FigureCanvasAgg(scratch)
    artist = scratch.text(0.0, 0.0, text, fontsize=fontsize, fontweight=fontweight)
    extent = artist.get_window_extent(renderer=scratch.canvas.get_renderer())
    return float(extent.width / scratch.dpi)


def widest(texts: Iterable[str], fontsize: float, fontweight: str = "normal") -> float:
    return max((text_width(text, fontsize, fontweight) for text in texts), default=0.0)


def write_text(
    canvas,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "center",
    size: float = 7.6,
    color: str = INK,
    weight: str = "normal",
) -> None:
    """Text on an inch-measured canvas whose y-axis points down, vertically centred on y."""
    canvas.text(x, y, text, fontsize=size, color=color, ha=ha, va="center", fontweight=weight)


def draw_line(canvas, x_start: float, x_end: float, y: float, color: str, linewidth: float) -> None:
    canvas.plot([x_start, x_end], [y, y], color=color, linewidth=linewidth, solid_capstyle="butt")


def series_style(index: int) -> SeriesStyle:
    return SeriesStyle(
        color=SERIES_COLORS[index % len(SERIES_COLORS)],
        marker=MARKERS[index % len(MARKERS)],
        linestyle=LINE_STYLES[index % len(LINE_STYLES)],
    )


def is_significant_p_value(p_value: float) -> bool:
    return bool(np.isfinite(p_value) and p_value < SIGNIFICANCE_ALPHA)


def format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "NA"
    if p_value < P_VALUE_TABLE_FLOOR:
        return f"< {P_VALUE_TABLE_FLOOR:.2f}"
    return f"{p_value:.2f}"


def format_statistic(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    magnitude = abs(value)
    if magnitude != 0.0 and (
        magnitude < STATISTIC_SCIENTIFIC_FLOOR or magnitude >= STATISTIC_SCIENTIFIC_CEILING
    ):
        return f"{value:.2e}"
    return f"{value:.3f}"


def diagnostic_color(index: int) -> str:
    return DIAGNOSTIC_COLORS[index % len(DIAGNOSTIC_COLORS)]


def style_diagnostic_axis(axis: Axes) -> None:
    """Open spines with the larger type used by the overlap and balance figures."""
    style_axis(axis)
    axis.tick_params(
        axis="both",
        which="major",
        labelsize=DIAGNOSTIC_TICK_SIZE,
        length=DIAGNOSTIC_TICK_LENGTH,
        pad=2.5,
    )
    axis.xaxis.label.set_size(DIAGNOSTIC_LABEL_SIZE)
    axis.yaxis.label.set_size(DIAGNOSTIC_LABEL_SIZE)
    axis.title.set_size(DIAGNOSTIC_TITLE_SIZE)
    axis.title.set_fontweight("bold")


def style_axis(axis: Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(SPINE_WIDTH)
    axis.spines["bottom"].set_linewidth(SPINE_WIDTH)
    axis.spines["left"].set_color(INK)
    axis.spines["bottom"].set_color(INK)
    axis.tick_params(
        axis="both",
        which="major",
        width=SPINE_WIDTH,
        length=TICK_LENGTH,
        direction="out",
        colors=INK,
        labelsize=TICK_LABEL_SIZE,
        pad=2,
    )
    axis.xaxis.label.set_size(AXIS_LABEL_SIZE)
    axis.yaxis.label.set_size(AXIS_LABEL_SIZE)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    axis.title.set_size(AXIS_LABEL_SIZE)
    axis.title.set_color(INK)
    axis.title.set_fontweight("regular")
    axis.grid(False)
    axis.set_axisbelow(True)


def mark_panel(
    axis: Axes,
    letter: str,
    x: float = -0.02,
    y: float = 1.03,
    fontsize: float = PANEL_LABEL_SIZE,
) -> None:
    axis.text(
        x,
        y,
        letter,
        transform=axis.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def panel_width_inches(axis: Axes) -> float:
    figure = axis.figure
    if figure is None:
        return 1.0
    return axis.get_position().width * float(figure.get_size_inches()[0])


def mark_diagnostic_panel(axis: Axes, index: int, left_inches: float = 0.0) -> None:
    """Panel letter on the title line, its left edge ``left_inches`` from the figure's left edge.

    The letter sits beside the chart title, above the axes, so it never meets tick or axis labels.
    """
    figure_width = float(axis.figure.get_size_inches()[0])
    position = axis.get_position()
    axes_left = position.x0 * figure_width
    axes_width = position.width * figure_width
    axes_height = position.height * float(axis.figure.get_size_inches()[1])
    axis.text(
        (left_inches - axes_left) / axes_width,
        1.0 + DIAGNOSTIC_TITLE_PAD_INCHES / axes_height,
        f"({panel_letter(index)})",
        transform=axis.transAxes,
        ha="left",
        va="baseline",
        fontsize=DIAGNOSTIC_PANEL_LETTER_SIZE,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def place_outside_legend(axis: Axes) -> None:
    axis.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        fontsize=LEGEND_FONT_SIZE,
    )


def visual_bottom_fraction(figure: Figure, artist) -> float:
    """Figure-fraction height of an artist's bottom edge, measured from its rendered extent."""
    renderer = figure.canvas.get_renderer()
    return float(artist.get_window_extent(renderer).y0 / figure.bbox.height)


def place_legend_under_axis(
    figure: Figure,
    anchor: Axes,
    handles_axis: Axes,
    ncol: int,
    fontsize: float = DIAGNOSTIC_LEGEND_SIZE,
) -> Legend:
    """Legend centred under ``anchor``, its top one stack gap below the rendered x label."""
    handles, labels = handles_axis.get_legend_handles_labels()
    position = anchor.get_position()
    figure_height = float(figure.get_size_inches()[1])
    gap = DIAGNOSTIC_STACK_GAP_INCHES / figure_height
    top = visual_bottom_fraction(figure, anchor.xaxis.label) - gap
    return figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=((position.x0 + position.x1) / 2, top),
        bbox_transform=figure.transFigure,
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        columnspacing=1.85,
        handletextpad=0.58,
        handlelength=1.85,
        borderpad=0.24,
        borderaxespad=0.0,
    )


def diagnostic_legend_clearance_inches() -> float:
    """Inches from an axes bottom to the top of the legend row: tick band, x label band, gap."""
    return DIAGNOSTIC_TICK_BAND_INCHES + DIAGNOSTIC_XLABEL_BAND_INCHES + DIAGNOSTIC_STACK_GAP_INCHES


def diagnostic_box_clearance_inches() -> float:
    """Inches from an axes bottom to the top of the sample-size boxes, below the legend row."""
    return diagnostic_legend_clearance_inches() + DIAGNOSTIC_LEGEND_BAND_INCHES + DIAGNOSTIC_STACK_GAP_INCHES


def set_diagnostic_xlabel(axis: Axes, text: str) -> None:
    """X label whose top sits one tick band below the axes, so the stack below is fixed in inches."""
    axis.set_xlabel(text, fontsize=DIAGNOSTIC_LABEL_SIZE)
    axes_height = axis.get_position().height * float(axis.figure.get_size_inches()[1])
    axis.xaxis.set_label_coords(0.5, -DIAGNOSTIC_TICK_BAND_INCHES / axes_height, transform=axis.transAxes)


def add_horizontal_reference(axis: Axes, location: float) -> None:
    axis.axhline(
        location,
        color=REFERENCE_COLOR,
        linestyle=REFERENCE_LINESTYLE,
        linewidth=REFERENCE_LINEWIDTH,
        zorder=1,
    )


def add_vertical_reference(axis: Axes, location: float, zorder: float) -> None:
    axis.axvline(
        location,
        color=REFERENCE_COLOR,
        linestyle=REFERENCE_LINESTYLE,
        linewidth=REFERENCE_LINEWIDTH,
        zorder=zorder,
    )


def plot_interval_estimates(
    estimates: pd.DataFrame,
    save_path: str,
    estimator_column: str,
    contrast_column: str,
    estimate_column: str,
    lower_column: str,
    upper_column: str,
    xlabel: str,
) -> None:
    with publication_style():
        figure = compose_interval_estimates(
            estimates=estimates,
            estimator_column=estimator_column,
            contrast_column=contrast_column,
            estimate_column=estimate_column,
            lower_column=lower_column,
            upper_column=upper_column,
            xlabel=xlabel,
        )
        save_figure(save_path, figure)
        plt.close(figure)


def plot_point_estimates(
    estimates: pd.DataFrame,
    save_path: str,
    estimator_column: str,
    contrast_column: str,
    estimate_column: str,
    xlabel: str,
) -> None:
    with publication_style():
        figure = compose_point_estimates(
            estimates=estimates,
            estimator_column=estimator_column,
            contrast_column=contrast_column,
            estimate_column=estimate_column,
            xlabel=xlabel,
        )
        save_figure(save_path, figure)
        plt.close(figure)


def compose_interval_estimates(
    estimates: pd.DataFrame,
    estimator_column: str,
    contrast_column: str,
    estimate_column: str,
    lower_column: str,
    upper_column: str,
    xlabel: str,
) -> Figure:
    groups, estimator_order = effect_groups(
        estimates=estimates,
        estimator_column=estimator_column,
        contrast_column=contrast_column,
        estimate_column=estimate_column,
        extra_columns=(lower_column, upper_column),
    )
    figure, axes = effect_figure(groups=groups)
    for panel_index, (contrast, group) in enumerate(groups):
        axis = axes[panel_index]
        draw_interval_panel(
            axis=axis,
            group=group,
            estimator_column=estimator_column,
            estimate_column=estimate_column,
            lower_column=lower_column,
            upper_column=upper_column,
            estimator_order=estimator_order,
            xlabel=xlabel if panel_index == len(groups) - 1 else "",
            contrast=contrast,
        )
        if len(groups) > 1:
            mark_panel(axis, panel_letter(panel_index))
    figure.tight_layout()
    return figure


def compose_point_estimates(
    estimates: pd.DataFrame,
    estimator_column: str,
    contrast_column: str,
    estimate_column: str,
    xlabel: str,
) -> Figure:
    groups, estimator_order = effect_groups(
        estimates=estimates,
        estimator_column=estimator_column,
        contrast_column=contrast_column,
        estimate_column=estimate_column,
        extra_columns=(),
    )
    figure, axes = effect_figure(groups=groups)
    for panel_index, (contrast, group) in enumerate(groups):
        axis = axes[panel_index]
        draw_point_panel(
            axis=axis,
            group=group,
            estimator_column=estimator_column,
            estimate_column=estimate_column,
            estimator_order=estimator_order,
            xlabel=xlabel if panel_index == len(groups) - 1 else "",
            contrast=contrast,
        )
        if len(groups) > 1:
            mark_panel(axis, panel_letter(panel_index))
    figure.tight_layout()
    return figure


def drop_nonfinite_effect_estimates(
    estimates: pd.DataFrame,
    estimate_column: str,
    *,
    figure_name: str,
) -> pd.DataFrame:
    """Return rows with finite point estimates; log and drop the rest for summary figures."""
    if estimates.empty or estimate_column not in estimates.columns:
        return estimates
    values = pd.to_numeric(estimates[estimate_column], errors="coerce")
    keep = np.isfinite(values.to_numpy(dtype=float, copy=False))
    if keep.all():
        return estimates
    for _, row in estimates.loc[~keep].iterrows():
        logger.warning(
            "Omitting non-finite %s for estimator=%s contrast=%s from %s.",
            estimate_column,
            row.get("estimator", "?"),
            row.get("contrast", "?"),
            figure_name,
        )
    return estimates.loc[keep].reset_index(drop=True)


def effect_groups(
    estimates: pd.DataFrame,
    estimator_column: str,
    contrast_column: str,
    estimate_column: str,
    extra_columns: tuple[str, ...],
) -> tuple[list[tuple[str, pd.DataFrame]], list[str]]:
    required = (estimator_column, contrast_column, estimate_column, *extra_columns)
    missing = [column for column in required if column not in estimates.columns]
    if missing:
        raise ValueError(f"Effect table is missing columns: {missing}")
    if estimates.empty:
        raise ValueError("Effect table has no rows.")
    frame = estimates.loc[:, list(required)].copy()
    estimate_values = pd.to_numeric(frame[estimate_column], errors="coerce")
    if estimate_values.isna().any():
        raise ValueError("Effect estimates contain missing values.")
    frame[estimate_column] = estimate_values
    for column in extra_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    estimator_order = list(dict.fromkeys(frame[estimator_column].astype(str)))
    groups: list[tuple[str, pd.DataFrame]] = []
    for contrast, contrast_rows in frame.groupby(contrast_column, sort=False):
        ordered = order_estimators(
            group=contrast_rows,
            estimator_column=estimator_column,
            estimator_order=estimator_order,
        )
        groups.append((str(contrast), ordered))
    return groups, estimator_order


def order_estimators(
    group: pd.DataFrame,
    estimator_column: str,
    estimator_order: list[str],
) -> pd.DataFrame:
    rank = {estimator: index for index, estimator in enumerate(estimator_order)}
    ordered = group.copy()
    ordered["estimator_rank"] = ordered[estimator_column].astype(str).map(rank)
    return (
        ordered.sort_values("estimator_rank", kind="mergesort")
        .drop(columns="estimator_rank")
        .reset_index(drop=True)
    )


def effect_figure(groups: list[tuple[str, pd.DataFrame]]) -> tuple[Figure, list[Axes]]:
    heights = [max(PANEL_HEIGHT, FOREST_ROW_INCHES * len(group) + FOREST_PANEL_PAD) for _, group in groups]
    figure_height = float(sum(heights))
    figure, axes = plt.subplots(
        nrows=len(groups),
        ncols=1,
        figsize=(EFFECT_FIGURE_WIDTH, figure_height),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    return figure, [axes[index, 0] for index in range(len(groups))]


def draw_interval_panel(
    axis: Axes,
    group: pd.DataFrame,
    estimator_column: str,
    estimate_column: str,
    lower_column: str,
    upper_column: str,
    estimator_order: list[str],
    xlabel: str,
    contrast: str,
) -> None:
    positions = row_positions(len(group))
    extent = [group[estimate_column].to_numpy(dtype=float)]
    indexed = group.reset_index(drop=True)
    for row_number in range(len(indexed)):
        row = indexed.iloc[row_number]
        estimate = float(row[estimate_column])
        lower = float(row[lower_column])
        upper = float(row[upper_column])
        style = series_style(estimator_order.index(str(row[estimator_column])))
        position = float(positions[row_number])
        if np.isfinite(lower) and np.isfinite(upper):
            extent.append(np.array([lower, upper], dtype=float))
            axis.errorbar(
                x=estimate,
                y=position,
                xerr=[[max(estimate - lower, 0.0)], [max(upper - estimate, 0.0)]],
                fmt="o",
                color=style.color,
                ecolor=style.color,
                markersize=MARKER_SIZE,
                elinewidth=ERROR_LINE_WIDTH,
                capsize=ERROR_CAP_SIZE,
                capthick=ERROR_LINE_WIDTH,
                linestyle="none",
                zorder=3,
            )
        else:
            axis.plot(
                estimate,
                position,
                linestyle="none",
                marker="o",
                color=style.color,
                markersize=MARKER_SIZE,
                zorder=3,
            )
    configure_effect_axis(
        axis=axis,
        positions=positions,
        labels=[display_estimator(str(estimator)) for estimator in group[estimator_column]],
        extent=np.concatenate(extent),
        xlabel=xlabel,
        contrast=contrast,
    )


def draw_point_panel(
    axis: Axes,
    group: pd.DataFrame,
    estimator_column: str,
    estimate_column: str,
    estimator_order: list[str],
    xlabel: str,
    contrast: str,
) -> None:
    positions = row_positions(len(group))
    colors = [
        series_style(estimator_order.index(str(estimator))).color
        for estimator in group[estimator_column]
    ]
    values = group[estimate_column].to_numpy(dtype=float)
    axis.barh(
        y=positions,
        width=values,
        height=BAR_HEIGHT,
        color=colors,
        zorder=2,
    )
    configure_effect_axis(
        axis=axis,
        positions=positions,
        labels=[display_estimator(str(estimator)) for estimator in group[estimator_column]],
        extent=values,
        xlabel=xlabel,
        contrast=contrast,
        reference_zorder=4,
    )


def configure_effect_axis(
    axis: Axes,
    positions: np.ndarray,
    labels: list[str],
    extent: np.ndarray,
    xlabel: str,
    contrast: str,
    reference_zorder: float = 1,
) -> None:
    add_vertical_reference(axis, 0.0, reference_zorder)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.set_ylim(-0.55, len(labels) - 0.45)
    lower, upper = padded_limits(extent, include_zero=True)
    axis.set_xlim(lower, upper)
    axis.set_xlabel(xlabel)
    axis.set_title(display_contrast(contrast), loc="center", pad=6)
    style_axis(axis)


def row_positions(row_count: int) -> np.ndarray:
    return np.arange(row_count, dtype=float)[::-1]


def draw_curve(
    axis: Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    style: SeriesStyle,
    label: str,
    marker: str,
    marker_size: float = MARKER_SIZE,
) -> None:
    axis.plot(
        x_values,
        y_values,
        color=style.color,
        linestyle=style.linestyle,
        linewidth=LINE_WIDTH,
        marker=marker,
        markersize=marker_size,
        markerfacecolor=style.color,
        markeredgecolor=style.color,
        markeredgewidth=0.4,
        label=label,
        zorder=2,
    )


EVALUATION_PANEL_WIDTH_INCHES = 2.7
EVALUATION_PLOT_WIDTH_INCHES = 1.6
EVALUATION_PLOT_LEFT_INCHES = 0.95
EVALUATION_PANEL_GAP_INCHES = 0.2
EVALUATION_RIGHT_PANEL_X_INCHES = EVALUATION_PANEL_WIDTH_INCHES + EVALUATION_PANEL_GAP_INCHES
EVALUATION_CHARTS_WIDTH_INCHES = EVALUATION_RIGHT_PANEL_X_INCHES + EVALUATION_PLOT_LEFT_INCHES + EVALUATION_PLOT_WIDTH_INCHES
EVALUATION_LABEL_X_INCHES = 0.5
EVALUATION_LETTER_X_INCHES = 0.7
EVALUATION_TITLE_INCHES = 0.24
EVALUATION_PLOT_HEIGHT_INCHES = 1.5
EVALUATION_TICK_BAND_INCHES = 0.46
EVALUATION_SUMMARY_GAP_INCHES = 0.45
EVALUATION_ROW_INCHES = 0.2
EVALUATION_CELL_PAD_INCHES = 0.09
EVALUATION_LEGEND_COLUMNS = 4
EVALUATION_LEGEND_TOP_INCHES = 0.04
EVALUATION_LEGEND_ROW_INCHES = 0.19
EVALUATION_LEGEND_GAP_INCHES = 0.08
EVALUATION_BOTTOM_PAD_INCHES = 0.06
# Chart titles sit this far above their axes, and their text rises about this far above its baseline.
EVALUATION_TITLE_RISE_INCHES = 5.0 / 72.0
EVALUATION_TITLE_ASCENT_INCHES = 0.09
MUTED_TABLE_INK = "#4A4A4A"
# Ten hues that stay apart from each other and stay visible on white. Each estimator keeps one
# slot, and the study's estimators land in distinct slots, so up to six lines never share a colour.
EVALUATION_COLORS = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # mauve
    "#332288",  # indigo
    "#E69F00",  # orange
    "#882255",  # wine
    "#44AA99",  # teal
    "#999933",  # olive
    "#A6761D",  # brown
)
CALIBRATION_TITLE = "Calibration"
RANKING_TITLE = "Targeting Operator Curve (TOC)"
CALIBRATION_X_LABEL = "Mean Predicted CATE"
CALIBRATION_Y_LABEL = "Mean Robust Proxy"
RANKING_X_LABEL = "Top Fraction Ranked by Benefit"
RANKING_Y_LABEL = "Excess Benefit"
# Prefix means at small q are single-score noise. The axis follows the curve from this fraction on.
TOC_BULK_FRACTION = 0.05
TOC_BULK_LIMIT_MULTIPLE = 2.0
SUMMARY_TITLE = "Summary Statistics"
SUMMARY_LABEL_HEADER = "Estimator"
SUMMARY_COLUMNS = ("ECETH", "AUTOC (p)")
ESTIMATOR_ORDER = tuple(ESTIMATOR_LABELS)


class EvaluationRow(ArbitraryTypesModel):
    label: str
    values: tuple[str, ...]
    emphasize: tuple[bool, ...] = ()


def estimator_style(estimator_id: str) -> SeriesStyle:
    """A fixed style per estimator, so one estimator keeps its colour in every figure.

    Known estimators take their position in ``ESTIMATOR_LABELS``. Unknown ones hash to a
    slot after that, so the mapping never depends on the order of the series passed in.
    Lines stay solid, without markers, so they never read as the dashed reference lines.
    Colour alone identifies the estimator.
    """
    if estimator_id in ESTIMATOR_ORDER:
        index = ESTIMATOR_ORDER.index(estimator_id)
    else:
        index = len(ESTIMATOR_ORDER) + zlib.crc32(estimator_id.encode("utf-8")) % 64
    return SeriesStyle(
        color=EVALUATION_COLORS[index % len(EVALUATION_COLORS)],
        marker="none",
        linestyle="solid",
    )


def plot_evaluation_figure(
    calibration: Sequence[CalibrationSeries],
    ranking: Sequence[RankingSeries],
    save_path: str,
) -> None:
    with publication_style():
        figure = compose_evaluation_figure(calibration=calibration, ranking=ranking)
        save_figure(save_path, figure)
        plt.close(figure)


def compose_evaluation_figure(
    calibration: Sequence[CalibrationSeries],
    ranking: Sequence[RankingSeries],
) -> Figure:
    """Calibration and targeting curves side by side, with one summary table to their right."""
    if not calibration or not ranking:
        raise ValueError("An evaluation figure needs calibration and ranking series.")
    estimator_ids = evaluation_estimator_ids(calibration=calibration, ranking=ranking)
    columns_per_legend_row = min(len(estimator_ids), EVALUATION_LEGEND_COLUMNS)
    legend_rows = -(-len(estimator_ids) // columns_per_legend_row)
    legend_height = (
        EVALUATION_LEGEND_TOP_INCHES + EVALUATION_LEGEND_ROW_INCHES * legend_rows + EVALUATION_LEGEND_GAP_INCHES
    )
    plot_top = legend_height + EVALUATION_TITLE_INCHES
    plot_bottom = plot_top + EVALUATION_PLOT_HEIGHT_INCHES
    rows = summary_table_rows(estimator_ids=estimator_ids, calibration=calibration, ranking=ranking)
    summary_left = EVALUATION_CHARTS_WIDTH_INCHES + EVALUATION_SUMMARY_GAP_INCHES
    summary_columns = summary_table_columns(SUMMARY_COLUMNS, rows)
    summary_width = summary_columns[-1][0] + summary_columns[-1][1]
    summary_height = summary_table_height(len(rows))
    summary_top = summary_block_top(plot_top=plot_top, plot_bottom=plot_bottom, summary_height=summary_height)
    summary_bottom = summary_top + summary_block_height(summary_height)
    width = summary_left + summary_width
    height = max(plot_bottom + EVALUATION_TICK_BAND_INCHES, summary_bottom) + EVALUATION_BOTTOM_PAD_INCHES
    figure = plt.figure(figsize=(width, height))

    # The legend centres over the two charts, not over the wider figure that now includes the table.
    charts_center = (EVALUATION_PLOT_LEFT_INCHES + EVALUATION_CHARTS_WIDTH_INCHES) / 2
    add_evaluation_legend(
        figure,
        estimator_ids,
        height=height,
        columns=columns_per_legend_row,
        center_x=charts_center / width,
    )

    calibration_axis = add_inch_axes(
        figure,
        EVALUATION_PLOT_LEFT_INCHES,
        plot_top,
        EVALUATION_PLOT_WIDTH_INCHES,
        EVALUATION_PLOT_HEIGHT_INCHES,
    )
    ranking_axis = add_inch_axes(
        figure,
        EVALUATION_RIGHT_PANEL_X_INCHES + EVALUATION_PLOT_LEFT_INCHES,
        plot_top,
        EVALUATION_PLOT_WIDTH_INCHES,
        EVALUATION_PLOT_HEIGHT_INCHES,
    )
    draw_calibration_axis(calibration_axis, calibration)
    draw_ranking_axis(ranking_axis, ranking)
    place_panel_letter(calibration_axis, PANEL_LETTERS[0])
    place_panel_letter(ranking_axis, PANEL_LETTERS[1])

    title_baseline = summary_top + EVALUATION_TITLE_ASCENT_INCHES
    figure.text(
        (summary_left + summary_width / 2) / width,
        1.0 - title_baseline / height,
        SUMMARY_TITLE,
        ha="center",
        va="baseline",
        fontsize=AXIS_LABEL_SIZE,
        fontweight="bold",
        color=INK,
    )
    summary_table_top = title_baseline + EVALUATION_TITLE_RISE_INCHES
    summary_table = add_inch_axes(figure, summary_left, summary_table_top, summary_width, summary_height)
    draw_summary_table(summary_table, SUMMARY_COLUMNS, rows)
    return figure


def summary_block_height(summary_height: float) -> float:
    """Summary title (ascent, then the title-to-table gap) followed by the table."""
    return EVALUATION_TITLE_ASCENT_INCHES + EVALUATION_TITLE_RISE_INCHES + summary_height


def summary_block_top(plot_top: float, plot_bottom: float, summary_height: float) -> float:
    """Top of the summary block, centred on the chart block from the top of the chart titles to the axes bottom."""
    chart_top = plot_top - EVALUATION_TITLE_RISE_INCHES - EVALUATION_TITLE_ASCENT_INCHES
    chart_height = plot_bottom - chart_top
    free_space = chart_height - summary_block_height(summary_height)
    return chart_top + max(0.0, free_space / 2)

def add_inch_axes(figure: Figure, left: float, top: float, width: float, height: float) -> Axes:
    figure_width, figure_height = figure.get_size_inches()
    return figure.add_axes(
        (left / figure_width, 1.0 - (top + height) / figure_height, width / figure_width, height / figure_height)
    )


def evaluation_estimator_ids(
    calibration: Sequence[CalibrationSeries],
    ranking: Sequence[RankingSeries],
) -> list[str]:
    """Alphabetical by display name, so every table and legend lists estimators in the same order."""
    ids = {item.estimator_id for item in [*calibration, *ranking]}
    return sorted(ids, key=lambda estimator_id: (display_estimator(estimator_id), estimator_id))


def add_evaluation_legend(
    figure: Figure,
    estimator_ids: Sequence[str],
    height: float,
    columns: int,
    center_x: float,
) -> None:
    handles = []
    for estimator_id in estimator_ids:
        style = estimator_style(estimator_id)
        handles.append(
            Line2D(
                [0.0],
                [0.0],
                color=style.color,
                linestyle=style.linestyle,
                linewidth=LINE_WIDTH,
            )
        )
    figure.legend(
        handles,
        [display_estimator(estimator_id) for estimator_id in estimator_ids],
        loc="upper center",
        bbox_to_anchor=(center_x, 1.0 - EVALUATION_LEGEND_TOP_INCHES / height),
        bbox_transform=figure.transFigure,
        ncol=columns,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        handlelength=2.0,
        columnspacing=1.2,
        handletextpad=0.5,
        labelspacing=0.3,
        borderaxespad=0.0,
    )


def summary_table_height(row_count: int) -> float:
    return EVALUATION_ROW_INCHES * (row_count + 1) + 0.02


def summary_value(statistic: float, p_value: float) -> str:
    return f"{format_statistic(statistic)} ({format_p_value(p_value)})"


def summary_table_rows(
    estimator_ids: Sequence[str],
    calibration: Sequence[CalibrationSeries],
    ranking: Sequence[RankingSeries],
) -> list[EvaluationRow]:
    """One row per estimator. ECETH is the point estimate. AUTOC keeps its p value, and a significant AUTOC cell is shaded."""
    calibration_by_estimator = {item.estimator_id: item for item in calibration}
    ranking_by_estimator = {item.estimator_id: item for item in ranking}
    rows = []
    for estimator_id in estimator_ids:
        calibration_item = calibration_by_estimator.get(estimator_id)
        ranking_item = ranking_by_estimator.get(estimator_id)
        eceth = format_statistic(calibration_item.eceth) if calibration_item is not None else "NA"
        autoc = summary_value(ranking_item.autoc, ranking_item.autoc_p_value) if ranking_item is not None else "NA"
        emphasize = (
            False,
            ranking_item is not None and is_significant_p_value(ranking_item.autoc_p_value),
        )
        rows.append(EvaluationRow(label=display_estimator(estimator_id), values=(eceth, autoc), emphasize=emphasize))
    return rows


def summary_table_columns(headers: Sequence[str], rows: Sequence[EvaluationRow]) -> list[tuple[float, float]]:
    """(left, width) in inches for the estimator column, then each value column."""
    label_width = max(
        widest([SUMMARY_LABEL_HEADER], METRIC_TABLE_FONT_SIZE, "bold"),
        widest([row.label for row in rows], METRIC_TABLE_FONT_SIZE),
    ) + 2 * EVALUATION_CELL_PAD_INCHES
    columns = [(0.0, label_width)]
    left = label_width
    for index, header in enumerate(headers):
        content = max(
            widest([header], METRIC_TABLE_FONT_SIZE, "bold"),
            widest([row.values[index] for row in rows], METRIC_TABLE_FONT_SIZE),
        )
        column_width = content + 2 * EVALUATION_CELL_PAD_INCHES
        columns.append((left, column_width))
        left += column_width
    return columns


def draw_summary_table(axis: Axes, headers: Sequence[str], rows: Sequence[EvaluationRow]) -> None:
    """Estimators down the left, one column per statistic; significant cells are shaded and bold."""
    columns = summary_table_columns(headers, rows)
    width = columns[-1][0] + columns[-1][1]
    height = summary_table_height(len(rows))
    axis.set_xlim(0.0, width)
    axis.set_ylim(height, 0.0)
    axis.axis("off")
    header_y = EVALUATION_ROW_INCHES / 2
    label_left = EVALUATION_CELL_PAD_INCHES
    axis.text(label_left, header_y, SUMMARY_LABEL_HEADER, ha="left", va="center",
              fontsize=METRIC_TABLE_FONT_SIZE, fontweight="bold", color=MUTED_TABLE_INK)
    for (left, column_width), header in zip(columns[1:], headers, strict=True):
        axis.text(left + column_width / 2, header_y, header, ha="center", va="center",
                  fontsize=METRIC_TABLE_FONT_SIZE, fontweight="bold", color=MUTED_TABLE_INK)
    axis.plot([0.0, width], [EVALUATION_ROW_INCHES] * 2,
              color=INK, linewidth=0.6, solid_capstyle="butt")
    for index, row in enumerate(rows):
        row_top = EVALUATION_ROW_INCHES * (index + 1)
        middle = row_top + EVALUATION_ROW_INCHES / 2
        axis.text(label_left, middle, row.label, ha="left", va="center", fontsize=METRIC_TABLE_FONT_SIZE, color=INK)
        for (left, column_width), value, significant in zip(
            columns[1:], row.values, row.emphasize, strict=True
        ):
            if significant:
                axis.add_patch(
                    plt.Rectangle(
                        (left, row_top),
                        column_width,
                        EVALUATION_ROW_INCHES,
                        facecolor=SIGNIFICANT_HIGHLIGHT_BAND,
                        edgecolor="none",
                        zorder=0,
                    )
                )
            axis.text(
                left + column_width / 2,
                middle,
                value,
                ha="center",
                va="center",
                fontsize=METRIC_TABLE_FONT_SIZE,
                color=INK,
                fontweight="bold" if significant else "normal",
            )
    bottom = height - 0.01
    axis.plot([0.0, width], [bottom, bottom],
              color=INK, linewidth=0.6, solid_capstyle="butt")


def place_panel_letter(axis: Axes, letter: str) -> None:
    """Panel letter in the top left margin, level with the top of the chart; the y label sits beside it."""
    width = EVALUATION_PLOT_WIDTH_INCHES
    axis.yaxis.set_label_coords(-EVALUATION_LABEL_X_INCHES / width, 0.5)
    axis.text(
        -EVALUATION_LETTER_X_INCHES / width,
        1.0,
        f"({letter})",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def draw_calibration_axis(axis: Axes, series: Sequence[CalibrationSeries]) -> None:
    coordinates: list[np.ndarray] = []
    for item in series:
        if item.predicted.size == 0 or item.observed.size == 0:
            raise ValueError("Calibration series has no bins.")
        style = estimator_style(item.estimator_id)
        order = np.argsort(item.predicted, kind="mergesort")
        draw_curve(
            axis=axis,
            x_values=item.predicted[order],
            y_values=item.observed[order],
            style=style,
            label="",
            marker="none",
        )
        coordinates.extend([item.predicted, item.observed])
    lower, upper = padded_limits(np.concatenate(coordinates), include_zero=False)
    axis.plot(
        [lower, upper],
        [lower, upper],
        color=REFERENCE_COLOR,
        linestyle=REFERENCE_LINESTYLE,
        linewidth=REFERENCE_LINEWIDTH,
        zorder=1,
    )
    axis.set_xlim(lower, upper)
    axis.set_ylim(lower, upper)
    axis.set_xlabel(CALIBRATION_X_LABEL)
    axis.set_ylabel(CALIBRATION_Y_LABEL)
    style_axis(axis)
    axis.set_title(CALIBRATION_TITLE, pad=5, fontsize=AXIS_LABEL_SIZE, fontweight="bold", color=INK)


def draw_ranking_axis(axis: Axes, series: Sequence[RankingSeries]) -> None:
    fractions: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for item in series:
        draw_curve(
            axis=axis,
            x_values=item.toc_fraction,
            y_values=item.toc_value,
            style=estimator_style(item.estimator_id),
            label="",
            marker="none",
        )
        fractions.append(np.asarray(item.toc_fraction, dtype=float))
        values.append(np.asarray(item.toc_value, dtype=float))
    add_horizontal_reference(axis, 0.0)
    lower, upper = toc_axis_limits(fraction=np.concatenate(fractions), value=np.concatenate(values))
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(lower, upper)
    ticks = np.linspace(0.0, 1.0, 6)
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{round(tick * 100)}%" for tick in ticks])
    axis.set_xlabel(RANKING_X_LABEL)
    axis.set_ylabel(RANKING_Y_LABEL)
    style_axis(axis)
    axis.set_title(RANKING_TITLE, pad=5, fontsize=AXIS_LABEL_SIZE, fontweight="bold", color=INK)


def toc_axis_limits(fraction: np.ndarray, value: np.ndarray) -> tuple[float, float]:
    """Y-limits from every curve on the panel, clipped to a multiple of the bulk extreme.

    The bulk is the largest absolute TOC at or after ``TOC_BULK_FRACTION``, pooled across lines.
    A prefix outside that window stays in the plotted series and is clipped by the axis.
    """
    paired_fraction = np.asarray(fraction, dtype=float)
    paired_value = np.asarray(value, dtype=float)
    if paired_fraction.shape != paired_value.shape:
        raise ValueError("TOC fraction and value must have the same shape.")
    finite = np.isfinite(paired_fraction) & np.isfinite(paired_value)
    paired_fraction = paired_fraction[finite]
    paired_value = paired_value[finite]
    if paired_value.size == 0:
        raise ValueError("The figure has no finite values to plot.")
    lower = min(float(np.min(paired_value)), 0.0)
    upper = max(float(np.max(paired_value)), 0.0)
    bulk = paired_value[paired_fraction >= TOC_BULK_FRACTION]
    if bulk.size > 0:
        clip = TOC_BULK_LIMIT_MULTIPLE * float(np.max(np.abs(bulk)))
        lower = max(lower, -clip)
        upper = min(upper, clip)
    return padded_limits(np.array([lower, upper], dtype=float), include_zero=True)


def padded_limits(values: np.ndarray, include_zero: bool) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("The figure has no finite values to plot.")
    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if include_zero:
        lower = min(lower, 0.0)
        upper = max(upper, 0.0)
    span = upper - lower
    if span == 0.0:
        span = 1.0
    pad = AXIS_PAD_FRACTION * span
    return lower - pad, upper + pad


def panel_letter(index: int) -> str:
    if index < len(PANEL_LETTERS):
        return PANEL_LETTERS[index]
    return str(index + 1)


