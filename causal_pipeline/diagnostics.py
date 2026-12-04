"""Propensity overlap and covariate balance diagnostics."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib import colors as mcolors
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from causallib.utils.stat_utils import calc_weighted_standardized_mean_differences
from pydantic import BaseModel, ConfigDict

from causal_pipeline.plotting.balance_figures import (
    COVARIATE_BALANCE_STEM,
    DEFAULT_MAX_COVARIATES,
    X_LABEL,
    balance_panels,
    draw_balance_panel,
    love_axes_height,
    plot_covariate_balance,
)
from causal_pipeline.core.aliases import alias_label_column
from causal_pipeline.core.config import JsonValue, OverlapConfig, TreatmentMode
from causal_pipeline.nuisance.crossfit import cross_fit_nuisances, dataset_groups, learner_random_state
from causal_pipeline.core.learners import build_learner
from causal_pipeline.core.data import (
    PROPENSITY_CLIP_FLOOR,
    CausalDataset,
    DataPartitions,
    ipw_weights_multi,
)
from causal_pipeline.plotting.figures import (
    DIAGNOSTIC_ANNOTATION_SIZE,
    DIAGNOSTIC_PANEL_GAP_INCHES,
    DIAGNOSTIC_STACK_GAP_INCHES,
    visual_bottom_fraction,
    DIAGNOSTIC_TICK_BAND_INCHES,
    DIAGNOSTIC_TICK_SIZE,
    DIAGNOSTIC_TITLE_BAND_INCHES,
    DIAGNOSTIC_TITLE_PAD_INCHES,
    DIAGNOSTIC_TITLE_SIZE,
    INK,
    add_inch_axes,
    diagnostic_box_clearance_inches,
    diagnostic_color,
    mark_diagnostic_panel,
    place_legend_under_axis,
    publication_style,
    set_diagnostic_xlabel,
    style_diagnostic_axis,
    text_width,
    widest,
)
from causal_pipeline.core.utils import DEFAULT_FIGURE_FORMAT, figure_file, save_figure, write_dataframe

AUSTIN_SMD_RESCALE = float(np.sqrt(2.0))
OVERLAP_HISTOGRAM_BINS = 30
OVERLAP_AXES_WIDTH_INCHES = 3.30
OVERLAP_AXES_HEIGHT_INCHES = 2.90
OVERLAP_LEFT_MARGIN_INCHES = 0.62
OVERLAP_RIGHT_MARGIN_INCHES = 0.28
HISTOGRAM_ALPHA = 0.32
HISTOGRAM_EDGE_WIDTH = 1.05
PROPENSITY_AXIS_MIN = 0.0
PROPENSITY_AXIS_MAX = 1.0
PROPENSITY_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROPENSITY_TICK_LABELS = ("0", "0.25", "0.5", "0.75", "1")
OVERLAP_TITLE = "Propensity Overlap"
DIAGNOSTICS_DIRNAME = "diagnostics"
PROPENSITY_OVERLAP_STEM = "propensity_overlap"
PROPENSITY_BALANCE_STEM = "propensity_balance"
DIAGNOSTIC_PAIR_FIGURE_NAME = figure_file(PROPENSITY_BALANCE_STEM)
PAIR_TOP_INCHES = 0.10
BOTTOM_MARGIN_INCHES = 0.12
SAMPLE_SIZE_FONT_SIZE = DIAGNOSTIC_ANNOTATION_SIZE
ARM_SAMPLE_BOX_PAD_X_INCHES = 0.21
ARM_SAMPLE_BOX_PAD_Y_INCHES = 0.13
ARM_SAMPLE_BOX_LINE_INCHES = 0.22
ARM_SAMPLE_BOX_GAP_INCHES = 0.30
ARM_SAMPLE_BOX_LINEWIDTH = 1.05
ARM_SAMPLE_BOX_FACE_WHITE = 0.93
ARM_SAMPLE_BOX_EDGE_WHITE = 0.58
ARM_SAMPLE_BOX_CORNER_FRACTION = 0.22
# Joint figure: propensity column on the left, covariate balance on the right with its labels between.
PAIR_LEFT_MARGIN_INCHES = OVERLAP_LEFT_MARGIN_INCHES
PAIR_COLUMN_GAP_INCHES = 0.50
PAIR_LABEL_GAP_INCHES = 0.10
PAIR_BALANCE_WIDTH_INCHES = 3.10
PAIR_RIGHT_MARGIN_INCHES = OVERLAP_RIGHT_MARGIN_INCHES

logger = logging.getLogger(__name__)

PARTITION_COLUMN = "__overlap_partition"


def draw_propensity_histogram(
    axis: Axes,
    probabilities: np.ndarray,
    treatment: np.ndarray,
    treatment_values: list[JsonValue],
) -> None:
    bins = np.linspace(PROPENSITY_AXIS_MIN, PROPENSITY_AXIS_MAX, OVERLAP_HISTOGRAM_BINS + 1)
    for arm_index, arm in enumerate(treatment_values):
        color = diagnostic_color(arm_index)
        mask = treatment == arm
        axis.hist(
            probabilities[mask],
            bins=bins,
            range=(PROPENSITY_AXIS_MIN, PROPENSITY_AXIS_MAX),
            density=True,
            histtype="stepfilled",
            color=color,
            alpha=HISTOGRAM_ALPHA,
            edgecolor=color,
            linewidth=HISTOGRAM_EDGE_WIDTH,
            label=str(arm),
            zorder=2,
        )
        axis.hist(
            probabilities[mask],
            bins=bins,
            range=(PROPENSITY_AXIS_MIN, PROPENSITY_AXIS_MAX),
            density=True,
            histtype="step",
            color=color,
            linewidth=HISTOGRAM_EDGE_WIDTH,
            label="_nolegend_",
            zorder=3,
        )


class DiagnosticResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    propensity_overlap_path: str | None
    covariate_balance: pd.DataFrame
    covariate_balance_trimmed: pd.DataFrame | None = None
    overlap_counts: pd.DataFrame


class OverlapRun(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    partitions: DataPartitions
    diagnostics: DiagnosticResult


class OverlapPreprocessor:
    """Score the pooled sample once, write overlap diagnostics, then optionally trim."""

    def __init__(
        self,
        overlap: OverlapConfig,
        minimum_folds: int,
        figure_format: str = DEFAULT_FIGURE_FORMAT,
        alias_dictionary: dict[str, str] | None = None,
    ) -> None:
        self.overlap = overlap
        self.minimum_folds = minimum_folds
        self.figure_format = figure_format
        self.alias_dictionary = alias_dictionary

    def run(
        self,
        partitions: DataPartitions,
        results_root: str | None = None,
    ) -> OverlapRun:
        logger.info("Running overlap preprocessing on the pooled analysis sample...")
        pooled = stack_partitions(partitions)
        propensity_learner = build_learner(
            self.overlap.propensity_learner,
            "classification",
            self.overlap.random_state,
        )
        _, propensity = cross_fit_nuisances(
            covariates=pooled.X_adjustment.copy(),
            treatment=pooled.treatment_series,
            outcome=pooled.outcome_series,
            treatment_values=pooled.treatment_values,
            propensity_learner=propensity_learner,
            outcome_learner=None,
            binary_outcome=False,
            n_folds=self.overlap.n_folds,
            random_state=learner_random_state(propensity_learner, self.overlap.random_state),
            clip_bounds=None,
            groups=dataset_groups(pooled),
            log_scope="overlap",
        )
        overlap_name = figure_file(PROPENSITY_OVERLAP_STEM, self.figure_format)
        overlap_path = f"{DIAGNOSTICS_DIRNAME}/{overlap_name}"
        save_path = None
        if results_root is not None:
            save_path = str(Path(results_root) / overlap_path)
        plot_overlap(
            treatment=pooled.treatment_series.to_numpy(),
            probabilities=propensity,
            treatment_mode=pooled.treatment_mode,
            treatment_values=pooled.treatment_values,
            control_value=pooled.control_value,
            save_path=save_path,
        )
        if save_path is not None:
            write_dataframe(
                Path(save_path).with_suffix(".csv"),
                propensity_overlap_frame(
                    treatment=pooled.treatment_series.to_numpy(),
                    probabilities=propensity,
                    treatment_mode=pooled.treatment_mode,
                    treatment_values=pooled.treatment_values,
                    control_value=pooled.control_value,
                ),
            )
        balance = covariate_balance(
            covariates=pooled.X_adjustment.copy(),
            dataset=pooled,
            weights=overlap_weights(
                dataset=pooled,
                propensity=propensity,
                stabilized=self.overlap.stabilized_weights,
            ),
        )
        if results_root is not None:
            plot_covariate_balance(
                balance=balance,
                save_path=str(
                    Path(results_root)
                    / DIAGNOSTICS_DIRNAME
                    / figure_file(COVARIATE_BALANCE_STEM, self.figure_format)
                ),
                alias_dictionary=self.alias_dictionary,
            )
            plot_diagnostic_pair(
                treatment=pooled.treatment_series.to_numpy(),
                probabilities=propensity,
                treatment_mode=pooled.treatment_mode,
                treatment_values=pooled.treatment_values,
                control_value=pooled.control_value,
                balance=balance,
                save_path=str(
                    Path(results_root)
                    / DIAGNOSTICS_DIRNAME
                    / figure_file(PROPENSITY_BALANCE_STEM, self.figure_format)
                ),
                alias_dictionary=self.alias_dictionary,
            )
        trimmed_balance = None
        reduced = partitions
        if self.overlap.trim_bounds is not None:
            reduced = trim_partitions(
                partitions=partitions,
                propensity=propensity,
                trim_bounds=self.overlap.trim_bounds,
                minimum_folds=max(self.minimum_folds, self.overlap.n_folds),
            )
            trimmed_pool = stack_partitions(reduced)
            trimmed_balance = covariate_balance(
                covariates=trimmed_pool.X_adjustment.copy(),
                dataset=trimmed_pool,
                weights=overlap_weights(
                    dataset=trimmed_pool,
                    propensity=propensity.loc[trimmed_pool.df.index],
                    stabilized=self.overlap.stabilized_weights,
                ),
            )
        counts = overlap_counts(before=partitions, after=reduced)
        logger.info("...Finished overlap preprocessing")
        return OverlapRun(
            partitions=reduced,
            diagnostics=DiagnosticResult(
                propensity_overlap_path=overlap_path if save_path is not None else None,
                covariate_balance=balance,
                covariate_balance_trimmed=trimmed_balance,
                overlap_counts=counts,
            ),
        )


def stack_partitions(partitions: DataPartitions) -> CausalDataset:
    """Bind estimation and test rows without changing which partition each row belongs to."""
    frames = [labeled_partition(partitions.estimation, "estimation")]
    if partitions.test is not None:
        frames.append(labeled_partition(partitions.test, "test"))
    stacked = pd.concat(frames, axis=0)
    if stacked.index.has_duplicates:
        raise ValueError("Overlap scoring requires a unique row index.")
    return CausalDataset(data=partitions.estimation.data, df=stacked.drop(columns=PARTITION_COLUMN))


def labeled_partition(dataset: CausalDataset, name: str) -> pd.DataFrame:
    frame = dataset.df.copy()
    frame[PARTITION_COLUMN] = name
    return frame


def trim_partitions(
    partitions: DataPartitions,
    propensity: pd.DataFrame,
    trim_bounds: tuple[float, float],
    minimum_folds: int,
) -> DataPartitions:
    mask = covariate_overlap_mask(propensity, trim_bounds)
    estimation = filter_dataset(partitions.estimation, mask)
    test = None if partitions.test is None else filter_dataset(partitions.test, mask)
    require_overlap_sample(estimation, minimum_folds, "estimation")
    if test is not None:
        require_overlap_sample(test, 1, "test")
    logger.info(
        "Trimmed the overlap sample from %s to %s estimation rows",
        len(partitions.estimation.df),
        len(estimation.df),
    )
    return DataPartitions(estimation=estimation, test=test)


def filter_dataset(dataset: CausalDataset, mask: pd.Series) -> CausalDataset:
    kept = dataset.df.loc[mask.reindex(dataset.df.index).fillna(False)].copy()
    return CausalDataset(data=dataset.data, df=kept)


def covariate_overlap_mask(propensity: pd.DataFrame, trim_bounds: tuple[float, float]) -> pd.Series:
    """Keep x when every arm probability lies inside the trim bounds."""
    lower, upper = trim_bounds
    values = propensity.to_numpy(dtype=float)
    inside = np.all((values >= lower) & (values <= upper), axis=1)
    finite = np.isfinite(values).all(axis=1)
    return pd.Series(inside & finite, index=propensity.index)


def require_overlap_sample(dataset: CausalDataset, minimum_folds: int, partition: str) -> None:
    counts = dataset.treatment_series.value_counts()
    for arm in dataset.treatment_values:
        available = int(counts.get(arm, 0))
        if available < minimum_folds:
            raise ValueError(
                f"Overlap trimming left {available} rows in arm {arm} on the {partition} partition. "
                f"Cross-fitting needs at least {minimum_folds}."
            )


def overlap_counts(before: DataPartitions, after: DataPartitions) -> pd.DataFrame:
    rows = [
        partition_count("estimation", before.estimation, after.estimation),
    ]
    if before.test is not None and after.test is not None:
        rows.append(partition_count("test", before.test, after.test))
    return pd.DataFrame(rows)


def partition_count(name: str, before: CausalDataset, after: CausalDataset) -> dict[str, int | str]:
    return {
        "partition": name,
        "rows_before": len(before.df),
        "rows_after": len(after.df),
    }


class ArmSampleSize(NamedTuple):
    label: str
    count: int
    effective_sample_size: float


def kish_effective_sample_size(weights: np.ndarray) -> float:
    """Kish ESS, (sum w)^2 / sum w^2. A constant scale cancels, so it is unchanged by stabilization."""
    finite = np.asarray(weights, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    weight_sum = float(np.sum(finite))
    square_sum = float(np.sum(np.square(finite)))
    if square_sum == 0.0:
        return 0.0
    return weight_sum**2 / square_sum


def arm_effective_sample_sizes(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
) -> list[ArmSampleSize]:
    """Kish ESS within each arm on the rows drawn in the overlap figure.

    Cross-fitting, when the overlap stage uses it, has already stored one
    out-of-fold propensity per row. Estimation and test rows are already
    pooled in that vector. Each row contributes its own weight once; fold
    membership is not averaged. The weight is the inverse probability of the
    received arm, floored the same way as the balance weights.
    """
    if len(treatment) != len(probabilities):
        raise ValueError("Treatment and propensity rows differ.")
    received = propensity_of_received_arm(
        treatment=treatment,
        probabilities=probabilities,
        treatment_mode=treatment_mode,
        treatment_values=treatment_values,
    )
    weights = 1.0 / np.clip(received, PROPENSITY_CLIP_FLOOR, None)
    sizes = []
    for arm in treatment_values:
        mask = treatment == arm
        sizes.append(
            ArmSampleSize(
                label=str(arm),
                count=int(np.sum(mask)),
                effective_sample_size=kish_effective_sample_size(weights[mask]),
            )
        )
    return sizes


def propensity_of_received_arm(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
) -> np.ndarray:
    """P(T = T_i | X_i). A missing binary column is the complement of the column that is present."""
    received = np.full(len(treatment), np.nan, dtype=float)
    known = [arm for arm in treatment_values if propensity_column(probabilities, arm) is not None]
    for arm in known:
        mask = treatment == arm
        received[mask] = probability_of_arm(probabilities, arm)[mask]
    if treatment_mode != TreatmentMode.BINARY or len(known) != 1:
        return received
    missing = [arm for arm in treatment_values if arm not in known]
    if len(missing) != 1:
        return received
    present_probability = probability_of_arm(probabilities, known[0])
    mask = treatment == missing[0]
    received[mask] = 1.0 - present_probability[mask]
    return received


def propensity_column(probabilities: pd.DataFrame, arm: JsonValue) -> str | None:
    for column in probabilities.columns:
        if column == arm or str(column) == str(arm):
            return str(column)
    return None


def blend_toward_white(hex_color: str, white_fraction: float) -> str:
    red, green, blue = mcolors.to_rgb(hex_color)
    weight = float(np.clip(white_fraction, 0.0, 1.0))
    mixed = (
        weight + (1.0 - weight) * red,
        weight + (1.0 - weight) * green,
        weight + (1.0 - weight) * blue,
    )
    return mcolors.to_hex(mixed, keep_alpha=False)


def arm_sample_box_style(arm_index: int) -> tuple[str, str, str]:
    accent = diagnostic_color(arm_index)
    face = blend_toward_white(accent, ARM_SAMPLE_BOX_FACE_WHITE)
    edge = blend_toward_white(accent, ARM_SAMPLE_BOX_EDGE_WHITE)
    return face, edge, accent


def format_effective_sample_size(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{float(value):.1f}"


def arm_sample_label(sample: ArmSampleSize) -> str:
    ess = format_effective_sample_size(sample.effective_sample_size)
    return f"{sample.label}: SS = {sample.count}, ESS = {ess}"


def format_arm_sample_sizes(samples: Sequence[ArmSampleSize]) -> str:
    return "; ".join(arm_sample_label(sample) for sample in samples)


def treatment_sample_heading(label: str) -> str:
    return f"Treatment {label}"


def arm_sample_box_lines(sample: ArmSampleSize) -> list[str]:
    ess = format_effective_sample_size(sample.effective_sample_size)
    return [
        treatment_sample_heading(sample.label),
        f"SS = {sample.count}",
        f"ESS = {ess}",
    ]


def arm_sample_box_width(sample: ArmSampleSize) -> float:
    lines = arm_sample_box_lines(sample)
    return max(text_width(line, SAMPLE_SIZE_FONT_SIZE) for line in lines) + 2.0 * ARM_SAMPLE_BOX_PAD_X_INCHES


def arm_sample_boxes_inches(arm_count: int) -> float:
    if arm_count < 1:
        return 0.0
    return 2.0 * ARM_SAMPLE_BOX_PAD_Y_INCHES + ARM_SAMPLE_BOX_LINE_INCHES * 3.0


def bottom_stack_inches(arm_count: int) -> float:
    """Room below the last x-axis: tick and x label, gap, legend, gap, sample boxes, bottom margin."""
    return diagnostic_box_clearance_inches() + arm_sample_boxes_inches(arm_count) + BOTTOM_MARGIN_INCHES


def panel_stack_tops(
    heights: Sequence[float],
    shows_tick_labels: Sequence[bool],
) -> tuple[list[float], float]:
    """Axes tops and the bottom of the last axes, in inches from the figure top, for stacked panels.

    Each panel reserves a title band above its axes. Between two panels the gap holds the upper
    panel's tick labels when they are drawn, then a fixed panel gap.
    """
    tops: list[float] = []
    cursor = PAIR_TOP_INCHES
    last = len(heights) - 1
    for index, height in enumerate(heights):
        tops.append(cursor + DIAGNOSTIC_TITLE_BAND_INCHES)
        cursor += DIAGNOSTIC_TITLE_BAND_INCHES + height
        if index < last:
            tick_band = DIAGNOSTIC_TICK_BAND_INCHES if shows_tick_labels[index] else 0.0
            cursor += tick_band + DIAGNOSTIC_PANEL_GAP_INCHES
    return tops, cursor


def add_panel_stack(
    figure: Figure,
    left: float,
    width: float,
    heights: Sequence[float],
    shows_tick_labels: Sequence[bool],
) -> tuple[list[Axes], float]:
    tops, bottom = panel_stack_tops(heights, shows_tick_labels)
    axes = [
        add_inch_axes(figure, left, top, width, height)
        for top, height in zip(tops, heights, strict=True)
    ]
    return axes, bottom


def place_arm_sample_size_boxes(
    figure: Figure,
    anchor: Axes,
    legend: Legend,
    samples: Sequence[ArmSampleSize],
) -> None:
    """One centred box per treatment arm, one stack gap below the rendered legend."""
    if not samples:
        return
    figure_height = float(figure.get_size_inches()[1])
    figure_width = float(figure.get_size_inches()[0])
    position = anchor.get_position()
    column_center = (position.x0 + position.x1) / 2.0
    box_heights = arm_sample_boxes_inches(1)
    box_top = visual_bottom_fraction(figure, legend) - DIAGNOSTIC_STACK_GAP_INCHES / figure_height
    box_bottom = box_top - box_heights / figure_height
    widths = [arm_sample_box_width(sample) for sample in samples]
    total_width = sum(widths) + ARM_SAMPLE_BOX_GAP_INCHES * max(len(samples) - 1, 0)
    left = column_center - (total_width / figure_width) / 2.0
    cursor = left
    box_height_fraction = box_heights / figure_height
    for arm_index, (sample, width) in enumerate(zip(samples, widths, strict=True)):
        box_fraction = width / figure_width
        face, edge, accent = arm_sample_box_style(arm_index)
        rounding_size = (
            min(box_fraction, box_height_fraction) * ARM_SAMPLE_BOX_CORNER_FRACTION
        )
        patch = FancyBboxPatch(
            (cursor, box_bottom),
            box_fraction,
            box_height_fraction,
            boxstyle=f"round,pad=0.0,rounding_size={rounding_size}",
            linewidth=ARM_SAMPLE_BOX_LINEWIDTH,
            edgecolor=edge,
            facecolor=face,
            transform=figure.transFigure,
            clip_on=False,
        )
        figure.add_artist(patch)
        centre_x = cursor + box_fraction / 2.0
        line_top = box_top - ARM_SAMPLE_BOX_PAD_Y_INCHES / figure_height
        for line_index, line in enumerate(arm_sample_box_lines(sample)):
            y = line_top - (line_index + 0.5) * ARM_SAMPLE_BOX_LINE_INCHES / figure_height
            figure.text(
                centre_x,
                y,
                line,
                ha="center",
                va="center",
                fontsize=SAMPLE_SIZE_FONT_SIZE,
                fontweight="bold" if line_index == 0 else "normal",
                color=accent if line_index == 0 else INK,
                transform=figure.transFigure,
            )
        cursor += box_fraction + ARM_SAMPLE_BOX_GAP_INCHES / figure_width


def plot_overlap(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
    save_path: str | None = None,
) -> None:
    logger.info(
        "Overlap Kish effective sample size: %s",
        format_arm_sample_sizes(
            arm_effective_sample_sizes(
                treatment=treatment,
                probabilities=probabilities,
                treatment_mode=treatment_mode,
                treatment_values=treatment_values,
            )
        ),
    )
    with publication_style():
        figure = compose_propensity_overlap(
            treatment=treatment,
            probabilities=probabilities,
            treatment_mode=treatment_mode,
            treatment_values=treatment_values,
            control_value=control_value,
        )
        if save_path is not None:
            save_figure(save_path, figure)
        plt.close(figure)


def plot_diagnostic_pair(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
    balance: pd.DataFrame,
    save_path: str,
    max_covariates: int = DEFAULT_MAX_COVARIATES,
    alias_dictionary: dict[str, str] | None = None,
) -> None:
    with publication_style():
        figure = compose_diagnostic_pair(
            treatment=treatment,
            probabilities=probabilities,
            treatment_mode=treatment_mode,
            treatment_values=treatment_values,
            control_value=control_value,
            balance=balance,
            max_covariates=max_covariates,
            alias_dictionary=alias_dictionary,
        )
        save_figure(save_path, figure)
        plt.close(figure)


def compose_propensity_overlap(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
) -> Figure:
    """Propensity density panels, one per propensity, each with a near-square axes."""
    panel_count = overlap_panel_count(treatment_mode=treatment_mode, treatment_values=treatment_values)
    samples = arm_effective_sample_sizes(
        treatment=treatment,
        probabilities=probabilities,
        treatment_mode=treatment_mode,
        treatment_values=treatment_values,
    )
    heights = [OVERLAP_AXES_HEIGHT_INCHES] * panel_count
    shows_ticks = [index == panel_count - 1 for index in range(panel_count)]
    _, last_bottom = panel_stack_tops(heights, shows_ticks)
    width = OVERLAP_LEFT_MARGIN_INCHES + OVERLAP_AXES_WIDTH_INCHES + OVERLAP_RIGHT_MARGIN_INCHES
    figure = plt.figure(figsize=(width, last_bottom + bottom_stack_inches(len(treatment_values))))
    axes, _ = add_panel_stack(figure, OVERLAP_LEFT_MARGIN_INCHES, OVERLAP_AXES_WIDTH_INCHES, heights, shows_ticks)
    handle_axis = draw_overlap_panels(
        axes=axes,
        treatment=treatment,
        probabilities=probabilities,
        treatment_mode=treatment_mode,
        treatment_values=treatment_values,
        control_value=control_value,
    )
    if panel_count > 1:
        for index, axis in enumerate(axes):
            mark_diagnostic_panel(axis, index, left_inches=0.0)
    legend = place_legend_under_axis(
        figure=figure,
        anchor=axes[-1],
        handles_axis=handle_axis,
        ncol=len(treatment_values),
    )
    place_arm_sample_size_boxes(figure=figure, anchor=axes[-1], legend=legend, samples=samples)
    return figure


def compose_diagnostic_pair(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
    balance: pd.DataFrame,
    max_covariates: int = DEFAULT_MAX_COVARIATES,
    alias_dictionary: dict[str, str] | None = None,
) -> Figure:
    """Propensity overlap on the left and covariate balance on the right, both on a shared baseline."""
    labeled = alias_label_column(balance, "covariate", alias_dictionary)
    panels = balance_panels(labeled, max_covariates=max_covariates)
    overlap_count = overlap_panel_count(treatment_mode=treatment_mode, treatment_values=treatment_values)
    overlap_heights = [OVERLAP_AXES_HEIGHT_INCHES] * overlap_count
    balance_heights = [love_axes_height(frame) for _, frame in panels]
    if overlap_count == 1 and len(panels) == 1:
        matched_height = max(overlap_heights[0], balance_heights[0])
        overlap_heights = [matched_height]
        balance_heights = [matched_height]
    overlap_shows = [index == overlap_count - 1 for index in range(overlap_count)]
    balance_shows = [True] * len(panels)
    samples = arm_effective_sample_sizes(
        treatment=treatment,
        probabilities=probabilities,
        treatment_mode=treatment_mode,
        treatment_values=treatment_values,
    )
    _, overlap_bottom = panel_stack_tops(overlap_heights, overlap_shows)
    _, balance_bottom = panel_stack_tops(balance_heights, balance_shows)
    name_width = widest(
        (str(name) for _, frame in panels for name in frame["covariate"].tolist()),
        DIAGNOSTIC_TICK_SIZE,
    )
    overlap_right = PAIR_LEFT_MARGIN_INCHES + OVERLAP_AXES_WIDTH_INCHES
    label_left = overlap_right + PAIR_COLUMN_GAP_INCHES
    balance_left = label_left + name_width + PAIR_LABEL_GAP_INCHES
    figure_width = balance_left + PAIR_BALANCE_WIDTH_INCHES + PAIR_RIGHT_MARGIN_INCHES
    figure_height = max(overlap_bottom, balance_bottom) + bottom_stack_inches(len(treatment_values))
    figure = plt.figure(figsize=(figure_width, figure_height))
    overlap_axes, _ = add_panel_stack(
        figure, PAIR_LEFT_MARGIN_INCHES, OVERLAP_AXES_WIDTH_INCHES, overlap_heights, overlap_shows
    )
    balance_axes, _ = add_panel_stack(figure, balance_left, PAIR_BALANCE_WIDTH_INCHES, balance_heights, balance_shows)
    handle_axis = draw_overlap_panels(
        axes=overlap_axes,
        treatment=treatment,
        probabilities=probabilities,
        treatment_mode=treatment_mode,
        treatment_values=treatment_values,
        control_value=control_value,
    )
    for index, ((contrast, frame), axis) in enumerate(zip(panels, balance_axes, strict=True)):
        draw_balance_panel(
            axis=axis,
            frame=frame,
            xlabel=X_LABEL if index == len(balance_axes) - 1 else "",
            contrast=contrast,
        )
    for index, axis in enumerate(overlap_axes):
        mark_diagnostic_panel(axis, index, left_inches=0.0)
    for index, axis in enumerate(balance_axes, start=len(overlap_axes)):
        mark_diagnostic_panel(axis, index, left_inches=label_left)
    legend = place_legend_under_axis(
        figure=figure,
        anchor=overlap_axes[-1],
        handles_axis=handle_axis,
        ncol=len(treatment_values),
    )
    place_legend_under_axis(
        figure=figure,
        anchor=balance_axes[-1],
        handles_axis=balance_axes[0],
        ncol=2,
    )
    place_arm_sample_size_boxes(figure=figure, anchor=overlap_axes[-1], legend=legend, samples=samples)
    return figure


def overlap_panel_count(treatment_mode: TreatmentMode, treatment_values: Sequence[JsonValue]) -> int:
    if treatment_mode == TreatmentMode.BINARY:
        return 1
    return len(treatment_values)


def draw_overlap_panels(
    axes: Sequence[Axes],
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
) -> Axes:
    """Draw one density panel per propensity and return the axis that carries the legend."""
    if treatment_mode == TreatmentMode.BINARY:
        axis = axes[0]
        non_control = next(arm for arm in treatment_values if arm != control_value)
        draw_propensity_histogram(
            axis=axis,
            probabilities=probability_of_arm(probabilities, non_control),
            treatment=treatment,
            treatment_values=treatment_values,
        )
        finish_overlap_axis(axis, title=OVERLAP_TITLE, xlabel=f"P(T = {non_control} | X)")
        return axis
    for panel_index, arm in enumerate(treatment_values):
        axis = axes[panel_index]
        draw_propensity_histogram(
            axis=axis,
            probabilities=probability_of_arm(probabilities, arm),
            treatment=treatment,
            treatment_values=treatment_values,
        )
        xlabel = "Probability" if panel_index == len(treatment_values) - 1 else ""
        finish_overlap_axis(axis, title=f"P(T = {arm} | X)", xlabel=xlabel)
    return axes[0]


def finish_overlap_axis(axis: Axes, title: str, xlabel: str) -> None:
    style_diagnostic_axis(axis)
    axis.set_title(
        title,
        loc="center",
        pad=DIAGNOSTIC_TITLE_PAD_INCHES * 72.0,
        fontsize=DIAGNOSTIC_TITLE_SIZE,
        fontweight="bold",
        color=INK,
    )
    axis.set_ylabel("Density")
    axis.set_xlim(PROPENSITY_AXIS_MIN, PROPENSITY_AXIS_MAX)
    axis.set_xticks(list(PROPENSITY_TICKS))
    axis.set_xticklabels(list(PROPENSITY_TICK_LABELS))
    if xlabel == "":
        axis.tick_params(axis="x", labelbottom=False)
    else:
        set_diagnostic_xlabel(axis, xlabel)
    lower, upper = axis.get_ylim()
    ceiling = upper if upper > lower else 1.0
    axis.set_ylim(0.0, ceiling * 1.16 if ceiling > 0.0 else 1.0)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))


def covariate_balance(
    covariates: pd.DataFrame,
    dataset: CausalDataset,
    weights: np.ndarray,
) -> pd.DataFrame:
    treatment = dataset.treatment_series
    treatment_values = treatment.to_numpy()
    if dataset.treatment_mode == TreatmentMode.BINARY:
        treated = treatment_values != dataset.control_value
        rows = []
        for column in covariates.columns:
            values = covariates[column].astype(float).to_numpy()
            rows.append(
                {
                    "covariate": column,
                    "unweighted_smd": smd_two_groups(values[treated], values[~treated]),
                    "weighted_smd": smd_two_groups(
                        values[treated],
                        values[~treated],
                        weight_a=weights[treated],
                        weight_b=weights[~treated],
                    ),
                }
            )
        return pd.DataFrame(rows)

    rows = []
    levels = dataset.treatment_values
    for column in covariates.columns:
        values = covariates[column].astype(float).to_numpy()
        for index_a, arm_a in enumerate(levels):
            for arm_b in levels[index_a + 1 :]:
                mask_a = treatment_values == arm_a
                mask_b = treatment_values == arm_b
                rows.append(
                    {
                        "covariate": column,
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "unweighted_smd": smd_two_groups(values[mask_a], values[mask_b]),
                        "weighted_smd": smd_two_groups(
                            values[mask_a],
                            values[mask_b],
                            weight_a=weights[mask_a],
                            weight_b=weights[mask_b],
                        ),
                    }
                )
    pairwise = pd.DataFrame(rows)
    aggregate = pairwise.groupby("covariate", as_index=False).agg(
        max_abs_unweighted_smd=("unweighted_smd", lambda values: float(np.max(np.abs(values)))),
        max_abs_weighted_smd=("weighted_smd", lambda values: float(np.max(np.abs(values)))),
    )
    return pairwise.merge(aggregate, on="covariate", how="left")


def overlap_weights(
    dataset: CausalDataset,
    propensity: pd.DataFrame,
    stabilized: bool,
) -> np.ndarray:
    """Inverse-probability weights from an already cross-fit propensity."""
    levels = dataset.treatment_values
    matrix = propensity.loc[:, levels].to_numpy(dtype=float)
    weights = ipw_weights_multi(
        treatment=dataset.treatment_series.to_numpy(),
        propensity_matrix=matrix,
        treatment_levels=levels,
    )
    if not stabilized:
        return weights
    treatment = dataset.treatment_series.to_numpy()
    marginal = {arm: float(np.mean(treatment == arm)) for arm in levels}
    scale = np.array([marginal[value] for value in treatment], dtype=float)
    return weights * scale


def propensity_overlap_frame(
    treatment: np.ndarray,
    probabilities: pd.DataFrame,
    treatment_mode: TreatmentMode,
    treatment_values: list[JsonValue],
    control_value: JsonValue,
) -> pd.DataFrame:
    frame = pd.DataFrame({"treatment": treatment})
    if treatment_mode == TreatmentMode.BINARY:
        non_control = next(arm for arm in treatment_values if arm != control_value)
        frame["propensity"] = probability_of_arm(probabilities, non_control)
        return frame
    for arm in treatment_values:
        frame[f"propensity_{arm}"] = probability_of_arm(probabilities, arm)
    return frame


def probability_of_arm(probabilities: pd.DataFrame, arm: JsonValue) -> np.ndarray:
    for column in probabilities.columns:
        if column == arm or str(column) == str(arm):
            return probabilities[column].to_numpy(dtype=float)
    raise KeyError(arm)


def smd_two_groups(
    group_a: np.ndarray,
    group_b: np.ndarray,
    weight_a: np.ndarray | None = None,
    weight_b: np.ndarray | None = None,
) -> float:
    """Austin standardized difference, with the unweighted variance in the denominator."""
    weights_a = np.ones(len(group_a)) if weight_a is None else weight_a
    weights_b = np.ones(len(group_b)) if weight_b is None else weight_b
    difference = calc_weighted_standardized_mean_differences(
        group_a,
        group_b,
        weights_a,
        weights_b,
        weighted_var=False,
    )
    if not np.isfinite(difference):
        return 0.0
    return float(difference * AUSTIN_SMD_RESCALE)
