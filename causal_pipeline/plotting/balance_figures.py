"""Love plot of covariate balance before and after inverse-probability weighting.

Each covariate is one row. Hollow circles are the unadjusted standardized mean difference
and filled circles are the weighted one, joined by a thin connector. Rows are ranked by
the unadjusted magnitude, largest first, and capped at ``max_covariates``. A pale band
and dotted lines mark the conventional ±0.1 balance threshold, and the dashed line marks
perfect balance.

Multi-arm analyses get one panel per arm contrast. The legend sits centred beneath the
chart in a single row of two columns.

The layout is explicit in inches so the axes stay close to square-ish and the vertical
gaps match the joint propensity figure.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from causal_pipeline.core.aliases import alias_label_column
from causal_pipeline.plotting.figures import (
    DIAGNOSTIC_LEGEND_BAND_INCHES,
    DIAGNOSTIC_LEGEND_SIZE,
    DIAGNOSTIC_MARKER_AREA,
    DIAGNOSTIC_STACK_GAP_INCHES,
    DIAGNOSTIC_TICK_BAND_INCHES,
    DIAGNOSTIC_TICK_SIZE,
    DIAGNOSTIC_TITLE_BAND_INCHES,
    DIAGNOSTIC_TITLE_PAD_INCHES,
    DIAGNOSTIC_TITLE_SIZE,
    DIAGNOSTIC_XLABEL_BAND_INCHES,
    INK,
    REFERENCE_COLOR,
    REFERENCE_LINEWIDTH,
    add_inch_axes,
    configure_effect_axis,
    diagnostic_color,
    display_contrast,
    mark_diagnostic_panel,
    place_legend_under_axis,
    publication_style,
    row_positions,
    set_diagnostic_xlabel,
    style_diagnostic_axis,
    widest,
)
from causal_pipeline.core.utils import figure_file, save_figure

COVARIATE_BALANCE_STEM = "covariate_balance"
COVARIATE_BALANCE_FIGURE_NAME = figure_file(COVARIATE_BALANCE_STEM)
DEFAULT_MAX_COVARIATES = 10
REQUIRED_COLUMNS = ("covariate", "unweighted_smd", "weighted_smd")
UNADJUSTED_LABEL = "Unadjusted"
WEIGHTED_LABEL = "Weighted"
UNADJUSTED_COLOR = diagnostic_color(1)
WEIGHTED_COLOR = diagnostic_color(0)
BALANCE_BAND_COLOR = "#F1F3F5"
CONNECTOR_COLOR = "#C5CED6"
CONNECTOR_WIDTH = 1.0
UNADJUSTED_EDGE_WIDTH = 1.2
WEIGHTED_EDGE_WIDTH = 0.6
THRESHOLD = 0.1
THRESHOLD_LINESTYLE = (0, (1.1, 1.6))
# Row pitch sets the axes height, so ten covariates give a near-square chart at this label width.
LOVE_ROW_INCHES = 0.27
LOVE_MIN_AXES_INCHES = 2.40
LOVE_AXES_WIDTH_INCHES = 3.10
LABEL_TO_AXES_INCHES = 0.16
RIGHT_MARGIN_INCHES = 0.30
TOP_MARGIN_INCHES = 0.10
BOTTOM_MARGIN_INCHES = 0.12
# Space from a panel's top edge to its axes top: title pad plus cap height plus a little air.
PANEL_TITLE_BAND_INCHES = DIAGNOSTIC_TITLE_BAND_INCHES
X_LABEL = "Standardized Mean Difference"
BALANCE_TITLE = "Covariate Balance"


def plot_covariate_balance(
    balance: pd.DataFrame,
    save_path: str,
    max_covariates: int = DEFAULT_MAX_COVARIATES,
    alias_dictionary: Mapping[str, str] | None = None,
) -> None:
    with publication_style():
        figure = compose_covariate_balance(
            balance,
            max_covariates=max_covariates,
            alias_dictionary=alias_dictionary,
        )
        save_figure(save_path, figure)
        plt.close(figure)


def compose_covariate_balance(
    balance: pd.DataFrame,
    max_covariates: int = DEFAULT_MAX_COVARIATES,
    alias_dictionary: Mapping[str, str] | None = None,
) -> Figure:
    if max_covariates < 1:
        raise ValueError("max_covariates must be at least 1.")
    labeled = alias_label_column(balance, "covariate", alias_dictionary)
    panels = balance_panels(labeled, max_covariates=max_covariates)
    with publication_style():
        label_width = max(
            widest(frame["covariate"].astype(str).tolist(), DIAGNOSTIC_TICK_SIZE) for _, frame in panels
        )
        axes_heights = [love_axes_height(frame) for _, frame in panels]
        figure_width = label_width + LABEL_TO_AXES_INCHES + LOVE_AXES_WIDTH_INCHES + RIGHT_MARGIN_INCHES
        figure_height = (
            TOP_MARGIN_INCHES
            + sum(PANEL_TITLE_BAND_INCHES + height + DIAGNOSTIC_TICK_BAND_INCHES for height in axes_heights)
            + DIAGNOSTIC_XLABEL_BAND_INCHES
            + DIAGNOSTIC_STACK_GAP_INCHES
            + DIAGNOSTIC_LEGEND_BAND_INCHES
            + BOTTOM_MARGIN_INCHES
        )
        figure = plt.figure(figsize=(figure_width, figure_height))
        axes: list[Axes] = []
        top = TOP_MARGIN_INCHES
        left = label_width + LABEL_TO_AXES_INCHES
        for index, ((contrast, frame), height) in enumerate(zip(panels, axes_heights, strict=True)):
            is_last = index == len(panels) - 1
            axis = add_inch_axes(
                figure,
                left,
                top + PANEL_TITLE_BAND_INCHES,
                LOVE_AXES_WIDTH_INCHES,
                height,
            )
            draw_balance_panel(axis=axis, frame=frame, xlabel=X_LABEL if is_last else "", contrast=contrast)
            axes.append(axis)
            top += PANEL_TITLE_BAND_INCHES + height + DIAGNOSTIC_TICK_BAND_INCHES
        if len(panels) > 1:
            for index, axis in enumerate(axes):
                mark_diagnostic_panel(axis, index, left_inches=0.0)
        place_legend_under_axis(
            figure=figure,
            anchor=axes[-1],
            handles_axis=axes[0],
            ncol=2,
            fontsize=DIAGNOSTIC_LEGEND_SIZE,
        )
    return figure


def love_axes_height(frame: pd.DataFrame) -> float:
    return max(LOVE_MIN_AXES_INCHES, LOVE_ROW_INCHES * len(frame))


def balance_panels(balance: pd.DataFrame, max_covariates: int) -> list[tuple[str, pd.DataFrame]]:
    """One panel for a binary contrast, one per arm pair for a multi-arm analysis."""
    missing = [column for column in REQUIRED_COLUMNS if column not in balance.columns]
    if missing:
        raise ValueError(f"Covariate balance table is missing columns: {missing}")
    if balance.empty:
        raise ValueError("Covariate balance table has no rows.")
    if "arm_a" not in balance.columns:
        return [("", top_covariates(balance, max_covariates))]
    return [
        (f"{arm_a}_vs_{arm_b}", top_covariates(frame, max_covariates))
        for (arm_a, arm_b), frame in balance.groupby(["arm_a", "arm_b"], sort=False)
    ]


def top_covariates(frame: pd.DataFrame, max_covariates: int) -> pd.DataFrame:
    """Covariates ranked by unadjusted |SMD|, largest first, keeping the first ``max_covariates``."""
    magnitude = np.abs(frame["unweighted_smd"].to_numpy(dtype=float))
    order = np.argsort(-magnitude, kind="mergesort")
    return frame.iloc[order[:max_covariates]]


def draw_balance_panel(axis: Axes, frame: pd.DataFrame, xlabel: str, contrast: str) -> None:
    positions = row_positions(len(frame))
    unadjusted = frame["unweighted_smd"].to_numpy(dtype=float)
    weighted = frame["weighted_smd"].to_numpy(dtype=float)
    axis.axvspan(-THRESHOLD, THRESHOLD, color=BALANCE_BAND_COLOR, linewidth=0, zorder=0)
    axis.hlines(
        positions,
        unadjusted,
        weighted,
        color=CONNECTOR_COLOR,
        linewidth=CONNECTOR_WIDTH,
        zorder=2,
    )
    for threshold in (-THRESHOLD, THRESHOLD):
        axis.axvline(
            threshold,
            color=REFERENCE_COLOR,
            linestyle=THRESHOLD_LINESTYLE,
            linewidth=REFERENCE_LINEWIDTH,
            zorder=1,
        )
    axis.scatter(
        unadjusted,
        positions,
        s=DIAGNOSTIC_MARKER_AREA,
        facecolors="white",
        edgecolors=UNADJUSTED_COLOR,
        linewidths=UNADJUSTED_EDGE_WIDTH,
        zorder=3,
        label=UNADJUSTED_LABEL,
    )
    axis.scatter(
        weighted,
        positions,
        s=DIAGNOSTIC_MARKER_AREA,
        color=WEIGHTED_COLOR,
        edgecolors="white",
        linewidths=WEIGHTED_EDGE_WIDTH,
        zorder=4,
        label=WEIGHTED_LABEL,
    )
    configure_effect_axis(
        axis=axis,
        positions=positions,
        labels=frame["covariate"].astype(str).tolist(),
        extent=np.concatenate([unadjusted, weighted, [-THRESHOLD, THRESHOLD]]),
        xlabel=xlabel,
        contrast=contrast,
        reference_zorder=1,
    )
    style_diagnostic_axis(axis)
    if xlabel:
        set_diagnostic_xlabel(axis, xlabel)
    title = BALANCE_TITLE if contrast == "" else display_contrast(contrast)
    axis.set_title(
        title,
        loc="center",
        pad=DIAGNOSTIC_TITLE_PAD_INCHES * 72.0,
        fontsize=DIAGNOSTIC_TITLE_SIZE,
        fontweight="bold",
        color=INK,
    )
