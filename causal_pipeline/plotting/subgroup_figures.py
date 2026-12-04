"""Forest-style tables for the population average treatment effect and pre-specified splits.

Three images are written per subgroup table.

The population figure has one row per treatment contrast: the average treatment effect
on the whole scored sample. It keeps the patient count and drops the variable and splits
columns, because there is no stratification. Each estimator gets an ATE block. The
estimate column is labeled ATE. On the source table that value is stored in
``effect_difference`` beside an empty cutoff, which is the population estimate, not a
subgroup contrast.

The subgroup figure has one row per pre-specified split and no population row. When
several treatment contrasts were estimated, rows are grouped by contrast. Each estimator
gets an ATE block labeled ATE Δ, the difference in average treatment effect across the
cutoff.

The difference figure has one row per subgroup split, grouped by contrast. It has two
unadjusted blocks. The split difference is the treated-minus-untreated outcome gap on
each side of the cutoff, differenced between the two sides. The group difference is the
mean outcome above the cutoff minus the mean outcome below it.

Columns are a shared descriptive part followed by blocks. Stratified figures use the
variable (split column), the splits (cutoff sides, or ``1 / 0`` for binary variables),
and the patient counts. The population figure uses only the patient counts. Each block
holds an estimate column, a confidence-interval column, a p column, and a forest column.

The figure is drawn on one canvas measured in inches. Column widths come from the text
each column holds, so spacing stays tight whatever the labels are.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from causal_pipeline.plotting.figures import (
    INK,
    REFERENCE_COLOR,
    display_contrast,
    display_estimator,
    draw_line,
    is_significant_p_value,
    publication_style,
    text_width,
    widest,
    write_text,
)
from causal_pipeline.core.aliases import resolve_alias
from causal_pipeline.core.config import ArbitraryTypesModel
from causal_pipeline.subgroup import ABOVE_CUTOFF_RULE, OVERALL_LABEL
from causal_pipeline.core.utils import DEFAULT_FIGURE_FORMAT, figure_file, save_figure

SUBGROUP_OVERALL_STEM = "overall_ate"
SUBGROUP_SPLITS_STEM = "subgroup_splits"
SUBGROUP_DIFFERENCES_STEM = "subgroup_differences"
SUBGROUP_OVERALL_FIGURE_NAME = figure_file(SUBGROUP_OVERALL_STEM)
SUBGROUP_SPLITS_FIGURE_NAME = figure_file(SUBGROUP_SPLITS_STEM)
SUBGROUP_DIFFERENCES_FIGURE_NAME = figure_file(SUBGROUP_DIFFERENCES_STEM)

DELTA = "Δ"
OVERALL_ATE_KIND = "overall_ate"
ATE_KIND = "ate"
SPLIT_KIND = "split"
GROUP_KIND = "group"
SPLIT_BLOCK_KEY = "split_difference"
GROUP_BLOCK_KEY = "group_difference"
SPLIT_DIFFERENCE_TITLE = "Split Difference"
GROUP_DIFFERENCE_TITLE = "Group Difference"
AXIS_LABELS = {
    OVERALL_ATE_KIND: "ATE",
    ATE_KIND: f"ATE {DELTA}",
    SPLIT_KIND: f"Split {DELTA}",
    GROUP_KIND: f"Group {DELTA}",
}
GROUP_HEADER = "Variable"
SPLITS_HEADER = "Splits"
PATIENTS_HEADER = "Patients"
P_HEADER = "p"
BINARY_SPLIT_TEXT = "1 / 0"

# Deep teal for the overall row: a calm accent that stays legible in print.
OVERALL_COLOR = "#1B5E7A"
OVERALL_BAND = "#E9F2F6"
MUTED_INK = "#4A4A4A"
RULE_COLOR = "#D0D0D0"

MARGIN_INCHES = 0.08
HEADER_PARENT_INCHES = 0.24
HEADER_SUB_INCHES = 0.22
TOP_PAD_INCHES = 0.06
GROUP_TITLE_INCHES = 0.26
ROW_INCHES = 0.27
AXIS_INCHES = 0.50
AXIS_TICKS_INCHES = 0.30

COLUMN_GAP_INCHES = 0.14
INNER_GAP_INCHES = 0.14
BLOCK_GAP_INCHES = 0.22
TEXT_GAP_INCHES = 0.10
FOREST_WIDTH_INCHES = 1.30

TEXT_FONT_SIZE = 7.6
PARENT_FONT_SIZE = 7.8
HEADER_FONT_SIZE = 7.4
TICK_FONT = 6.8
MARKER_SIZE = 4.2
INTERVAL_WIDTH = 1.0
ARROW_INCHES = 0.07
TICK_LENGTH_INCHES = 0.05
TICK_LABEL_OFFSET_INCHES = 0.08
AXIS_LABEL_OFFSET_INCHES = 0.30
TICK_TARGET_COUNT = 5
LIMIT_HALF_WIDTH_FACTOR = 1.25
CAP_CLIP_FACTOR = 2.5
P_FLOOR = 0.01
DEFAULT_INCLUDE_PVALUES = False
DEFAULT_HIGHLIGHT_SIGNIFICANT = True


class Interval(ArbitraryTypesModel):
    estimate: float
    lower: float
    upper: float
    pvalue: float


class Block(ArbitraryTypesModel):
    """One column block. ``kind`` picks the forest axis label and the shared forest scale."""

    key: str
    title: str
    kind: str


class SubgroupRow(ArbitraryTypesModel):
    group: str
    splits: str
    patients: str
    is_overall: bool
    intervals: Mapping[str, Interval]


class ContrastGroup(ArbitraryTypesModel):
    title: str
    rows: tuple[SubgroupRow, ...]


class TableModel(ArbitraryTypesModel):
    blocks: tuple[Block, ...]
    groups: tuple[ContrastGroup, ...]
    ci_percent: int
    show_stratification: bool = True
    include_pvalues: bool = DEFAULT_INCLUDE_PVALUES
    highlight_significant: bool = DEFAULT_HIGHLIGHT_SIGNIFICANT


class EstimateCell(ArbitraryTypesModel):
    estimate: str
    pvalue: str
    bounds: str


class Span(ArbitraryTypesModel):
    left: float
    right: float

    @property
    def center(self) -> float:
        return (self.left + self.right) / 2

    @property
    def width(self) -> float:
        return self.right - self.left


class BlockColumns(ArbitraryTypesModel):
    block: Block
    delta: Span
    bounds: Span
    pvalue: Span
    forest: Span

    @property
    def span(self) -> Span:
        return Span(left=self.delta.left, right=self.forest.right)


class TableLayout(ArbitraryTypesModel):
    left: float
    right: float
    group: Span | None
    splits: Span | None
    patients: Span
    blocks: tuple[BlockColumns, ...]

    @property
    def width(self) -> float:
        return self.right + MARGIN_INCHES

    @property
    def label_left(self) -> float:
        if self.group is not None:
            return self.group.left
        return self.patients.left


class VerticalLayout(ArbitraryTypesModel):
    header_top: float
    body_top: float
    axis_y: float
    height: float


def plot_subgroup_overall_table(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    save_path: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> None:
    """Write the population figure: one ATE block per estimator, no stratification columns."""
    if table.empty:
        return
    model = build_overall_model(
        table=table,
        split_order=split_order,
        alias_dictionary=alias_dictionary,
    )
    if not any(group.rows for group in model.groups):
        return
    _save_model(model, save_path)


def plot_subgroup_splits_table(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    save_path: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> None:
    """Write the subgroup figure: one ATE Δ block per estimator, no population row."""
    if table.empty:
        return
    model = build_table_model(
        table=table,
        split_order=split_order,
        alias_dictionary=alias_dictionary,
    )
    if not any(group.rows for group in model.groups):
        return
    _save_model(model, save_path)


def plot_subgroup_differences_table(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    save_path: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> None:
    """Write the difference figure: split difference first, then group difference."""
    if table.empty:
        return
    model = build_difference_model(
        table=table,
        split_order=split_order,
        alias_dictionary=alias_dictionary,
    )
    if not any(group.rows for group in model.groups):
        return
    _save_model(model, save_path)


def write_subgroup_figures(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    output_dir: str | Path,
    figure_format: str = DEFAULT_FIGURE_FORMAT,
    alias_dictionary: Mapping[str, str] | None = None,
) -> None:
    """Write the population ATE, subgroup ATE Δ, and unadjusted difference images into ``output_dir``."""
    output = Path(output_dir)
    plot_subgroup_overall_table(
        table,
        split_order,
        str(output / figure_file(SUBGROUP_OVERALL_STEM, figure_format)),
        alias_dictionary=alias_dictionary,
    )
    plot_subgroup_splits_table(
        table,
        split_order,
        str(output / figure_file(SUBGROUP_SPLITS_STEM, figure_format)),
        alias_dictionary=alias_dictionary,
    )
    plot_subgroup_differences_table(
        table,
        split_order,
        str(output / figure_file(SUBGROUP_DIFFERENCES_STEM, figure_format)),
        alias_dictionary=alias_dictionary,
    )


def _save_model(model: TableModel, save_path: str) -> None:
    with publication_style():
        figure = compose_subgroup_table(model)
        save_figure(save_path, figure)
        plt.close(figure)


# Data model


def estimate_blocks(table: pd.DataFrame, kind: str = ATE_KIND) -> tuple[Block, ...]:
    """One estimate block per estimator in ``table``.

    ``kind`` selects the column label: population ATE, or ATE Δ for subgroup splits.
    Safe to call on a table that stacks several scenarios, because it never groups rows.
    """
    estimators = unique_strings(table["estimator"])
    return tuple(
        Block(key=estimator, title=display_estimator(estimator), kind=kind) for estimator in estimators
    )


def difference_blocks() -> tuple[Block, ...]:
    """Split difference first, then group difference. Both are estimator-free."""
    return (
        Block(key=SPLIT_BLOCK_KEY, title=SPLIT_DIFFERENCE_TITLE, kind=SPLIT_KIND),
        Block(key=GROUP_BLOCK_KEY, title=GROUP_DIFFERENCE_TITLE, kind=GROUP_KIND),
    )


def build_overall_model(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    alias_dictionary: Mapping[str, str] | None = None,
) -> TableModel:
    return build_model(
        table=table,
        blocks=estimate_blocks(table, kind=OVERALL_ATE_KIND),
        split_order=split_order,
        make_group=overall_group,
        show_stratification=False,
        alias_dictionary=alias_dictionary,
    )


def build_table_model(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    alias_dictionary: Mapping[str, str] | None = None,
) -> TableModel:
    return build_model(
        table=table,
        blocks=estimate_blocks(table),
        split_order=split_order,
        make_group=contrast_group,
        show_stratification=True,
        alias_dictionary=alias_dictionary,
    )


def build_difference_model(
    table: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    alias_dictionary: Mapping[str, str] | None = None,
) -> TableModel:
    return build_model(
        table=table,
        blocks=difference_blocks(),
        split_order=split_order,
        make_group=difference_group,
        show_stratification=True,
        include_pvalues=False,
        alias_dictionary=alias_dictionary,
    )


def build_model(
    table: pd.DataFrame,
    blocks: tuple[Block, ...],
    split_order: Sequence[tuple[str, float]],
    make_group: Callable[
        [pd.DataFrame, Sequence[tuple[str, float]], str, Mapping[str, str] | None],
        ContrastGroup,
    ],
    show_stratification: bool,
    include_pvalues: bool = DEFAULT_INCLUDE_PVALUES,
    highlight_significant: bool = DEFAULT_HIGHLIGHT_SIGNIFICANT,
    alias_dictionary: Mapping[str, str] | None = None,
) -> TableModel:
    contrasts = unique_strings(table["contrast"])
    multi_contrast = len(contrasts) > 1
    groups = tuple(
        make_group(
            table.loc[table["contrast"].astype(str) == contrast],
            split_order,
            display_contrast(contrast) if multi_contrast else "",
            alias_dictionary,
        )
        for contrast in contrasts
    )
    ci_percent = round(float(table["confidence_level"].iloc[0]) * 100)
    return TableModel(
        blocks=blocks,
        groups=groups,
        ci_percent=ci_percent,
        show_stratification=show_stratification,
        include_pvalues=include_pvalues,
        highlight_significant=highlight_significant,
    )


def overall_group(
    frame: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    title: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> ContrastGroup:
    """Population row only. Patient count still comes from any split of the same sample."""
    overall = overall_row(frame, overall_patients(frame, split_order))
    rows = (overall,) if overall is not None else ()
    return ContrastGroup(title=title, rows=rows)


def contrast_group(
    frame: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    title: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> ContrastGroup:
    """Subgroup rows only. The population estimate is a separate figure."""
    split_rows = [
        row
        for column, cutoff in split_order
        if (row := split_row(frame, column, cutoff, alias_dictionary=alias_dictionary)) is not None
    ]
    return ContrastGroup(title=title, rows=tuple(split_rows))


def difference_group(
    frame: pd.DataFrame,
    split_order: Sequence[tuple[str, float]],
    title: str,
    alias_dictionary: Mapping[str, str] | None = None,
) -> ContrastGroup:
    """Split rows only. The difference blocks have no overall row."""
    rows = [
        row
        for column, cutoff in split_order
        if (
            row := difference_row(frame, column, cutoff, alias_dictionary=alias_dictionary)
        )
        is not None
    ]
    return ContrastGroup(title=title, rows=tuple(rows))


def matching_split_records(frame: pd.DataFrame, column: str, cutoff: float) -> pd.DataFrame:
    return frame.loc[(frame["column"] == column) & (frame["cutoff"] == cutoff)]


def overall_patients(frame: pd.DataFrame, split_order: Sequence[tuple[str, float]]) -> int | None:
    """Every split partitions the same scored sample, so any split gives the total."""
    for column, cutoff in split_order:
        matches = matching_split_records(frame, column, cutoff)
        if not matches.empty:
            first = matches.iloc[0]
            return int(first["n_above"]) + int(first["n_below"])
    return None


def overall_row(frame: pd.DataFrame, patients: int | None) -> SubgroupRow | None:
    overall = frame.loc[frame["cutoff"].isna()]
    if overall.empty:
        return None
    records = one_record_per_estimator(overall)
    return SubgroupRow(
        group=OVERALL_LABEL,
        splits="",
        patients="" if patients is None else str(patients),
        is_overall=True,
        intervals=present({key: interval_from(record, "effect") for key, record in records.items()}),
    )


def split_row(
    frame: pd.DataFrame,
    column: str,
    cutoff: float,
    alias_dictionary: Mapping[str, str] | None = None,
) -> SubgroupRow | None:
    matches = matching_split_records(frame, column, cutoff)
    if matches.empty:
        return None
    records = one_record_per_estimator(matches)
    first = next(iter(records.values()))
    return SubgroupRow(
        group=resolve_alias(column, alias_dictionary),
        splits=split_text(
            cutoff=cutoff,
            above_rule=str(first["above_rule"]),
            is_binary=as_bool(first["split_is_binary"]),
        ),
        patients=f"{int(first['n_above'])} / {int(first['n_below'])}",
        is_overall=False,
        intervals=present({key: interval_from(record, "effect") for key, record in records.items()}),
    )


def difference_row(
    frame: pd.DataFrame,
    column: str,
    cutoff: float,
    alias_dictionary: Mapping[str, str] | None = None,
) -> SubgroupRow | None:
    """Split and group differences do not depend on the estimator, so one shared row per split."""
    matches = matching_split_records(frame, column, cutoff)
    if matches.empty:
        return None
    records = list(one_record_per_estimator(matches).values())
    check_shared_differences(records)
    first = records[0]
    return SubgroupRow(
        group=resolve_alias(column, alias_dictionary),
        splits=split_text(
            cutoff=cutoff,
            above_rule=str(first["above_rule"]),
            is_binary=as_bool(first["split_is_binary"]),
        ),
        patients=f"{int(first['n_above'])} / {int(first['n_below'])}",
        is_overall=False,
        intervals=present(
            {
                SPLIT_BLOCK_KEY: interval_from(first, "treatment"),
                GROUP_BLOCK_KEY: interval_from(first, "outcome"),
            }
        ),
    )


def one_record_per_estimator(frame: pd.DataFrame) -> dict[str, pd.Series]:
    records: dict[str, pd.Series] = {}
    for _, record in frame.iterrows():
        estimator = str(record["estimator"])
        if estimator in records:
            raise ValueError(f"Estimator {estimator} has more than one row for one subgroup split.")
        records[estimator] = record
    return records


DIFFERENCE_CHECK_COLUMNS = (
    "n_above",
    "n_below",
    "treatment_difference",
    "treatment_ci_lower",
    "treatment_ci_upper",
    "treatment_pvalue",
    "outcome_difference",
    "outcome_ci_lower",
    "outcome_ci_upper",
    "outcome_pvalue",
)


def check_shared_differences(records: Sequence[pd.Series]) -> None:
    """Differences and counts do not depend on the estimator, so they must agree across it."""
    reference = np.array([float(records[0][column]) for column in DIFFERENCE_CHECK_COLUMNS])
    for record in records[1:]:
        values = np.array([float(record[column]) for column in DIFFERENCE_CHECK_COLUMNS])
        if not np.allclose(reference, values, equal_nan=True):
            raise ValueError("Split and group differences and counts must match across estimators for each split.")


def interval_from(record: pd.Series, prefix: str) -> Interval | None:
    estimate = float(record[f"{prefix}_difference"])
    if not np.isfinite(estimate):
        return None
    return Interval(
        estimate=estimate,
        lower=float(record[f"{prefix}_ci_lower"]),
        upper=float(record[f"{prefix}_ci_upper"]),
        pvalue=float(record[f"{prefix}_pvalue"]),
    )


def present(intervals: Mapping[str, Interval | None]) -> dict[str, Interval]:
    return {key: interval for key, interval in intervals.items() if interval is not None}


def as_bool(value: object) -> bool:
    """Flags come back as strings when the table has been round-tripped through CSV."""
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def split_text(cutoff: float, above_rule: str, is_binary: bool) -> str:
    """Binary splits are always ``1 / 0``. Continuous splits show both sides of the cutoff."""
    if is_binary:
        return BINARY_SPLIT_TEXT
    if above_rule != ABOVE_CUTOFF_RULE:
        raise ValueError(f"Unsupported above rule {above_rule}.")
    cut = format(cutoff, ".6g")
    return f"≥ {cut} / < {cut}"


def unique_strings(values: pd.Series) -> list[str]:
    return list(dict.fromkeys(values.astype(str)))


# Formatting


def format_number(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.2f}"


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < P_FLOOR:
        return f"<{P_FLOOR:g}"
    return f"{value:.2f}"


def estimate_cell(interval: Interval) -> EstimateCell:
    return EstimateCell(
        estimate=format_number(interval.estimate),
        pvalue=format_p(interval.pvalue),
        bounds=f"[{format_number(interval.lower)}, {format_number(interval.upper)}]",
    )


def format_tick(value: float) -> str:
    return f"{value:g}"


# Layout


def cell_for_row(row: SubgroupRow, key: str) -> EstimateCell | None:
    interval = row.intervals.get(key)
    return estimate_cell(interval) if interval is not None else None


def build_layout(model: TableModel) -> TableLayout:
    rows = [row for group in model.groups for row in group.rows]
    show_pvalues = model.include_pvalues
    patients_width = max(
        text_width(PATIENTS_HEADER, HEADER_FONT_SIZE, "bold"),
        widest((row.patients for row in rows), TEXT_FONT_SIZE),
    )
    cursor = MARGIN_INCHES
    group = None
    splits = None
    if model.show_stratification:
        group_width = max(
            text_width(GROUP_HEADER, HEADER_FONT_SIZE, "bold"),
            widest((row.group for row in rows if not row.is_overall), TEXT_FONT_SIZE),
            widest((row.group for row in rows if row.is_overall), TEXT_FONT_SIZE, "bold"),
        )
        splits_width = max(
            text_width(SPLITS_HEADER, HEADER_FONT_SIZE, "bold"),
            widest((row.splits for row in rows), TEXT_FONT_SIZE),
        )
        group = Span(left=cursor, right=cursor + group_width)
        cursor = group.right + COLUMN_GAP_INCHES
        splits = Span(left=cursor, right=cursor + splits_width)
        cursor = splits.right + COLUMN_GAP_INCHES
    patients = Span(left=cursor, right=cursor + patients_width)
    cursor = patients.right + BLOCK_GAP_INCHES

    ci_header = f"{model.ci_percent}% CI"
    block_columns = []
    for block in model.blocks:
        cells = [cell for row in rows if (cell := cell_for_row(row, block.key)) is not None]
        delta_width = max(
            [text_width(AXIS_LABELS[block.kind], HEADER_FONT_SIZE, "bold")]
            + [text_width(cell.estimate, TEXT_FONT_SIZE) for cell in cells]
        )
        bounds_width = max(
            [text_width(ci_header, HEADER_FONT_SIZE, "bold")]
            + [text_width(cell.bounds, TEXT_FONT_SIZE) for cell in cells]
        )
        delta = Span(left=cursor, right=cursor + delta_width)
        cursor = delta.right + INNER_GAP_INCHES
        bounds = Span(left=cursor, right=cursor + bounds_width)
        cursor = bounds.right + INNER_GAP_INCHES
        if show_pvalues:
            pvalue_width = max(
                [text_width(P_HEADER, HEADER_FONT_SIZE, "bold")]
                + [text_width(cell.pvalue, TEXT_FONT_SIZE) for cell in cells]
            )
            pvalue = Span(left=cursor, right=cursor + pvalue_width)
            cursor = pvalue.right + TEXT_GAP_INCHES
        else:
            pvalue = Span(left=cursor, right=cursor)
        # The estimator title is centred over the whole block, so the forest widens to fit it.
        title_width = text_width(block.title, PARENT_FONT_SIZE, "bold")
        filled = (pvalue.right if show_pvalues else bounds.right) - delta.left + TEXT_GAP_INCHES
        forest_width = max(FOREST_WIDTH_INCHES, title_width - filled)
        forest = Span(left=cursor, right=cursor + forest_width)
        cursor = forest.right + BLOCK_GAP_INCHES
        block_columns.append(
            BlockColumns(block=block, delta=delta, bounds=bounds, pvalue=pvalue, forest=forest)
        )
    return TableLayout(
        left=MARGIN_INCHES,
        right=cursor - BLOCK_GAP_INCHES,
        group=group,
        splits=splits,
        patients=patients,
        blocks=tuple(block_columns),
    )


def build_vertical_layout(model: TableModel) -> VerticalLayout:
    header_top = MARGIN_INCHES
    body_top = header_top + HEADER_PARENT_INCHES + HEADER_SUB_INCHES + TOP_PAD_INCHES
    body_height = sum(group_height(group) for group in model.groups)
    axis_y = body_top + body_height
    height = axis_y + axis_block_inches(with_label=True) + MARGIN_INCHES
    return VerticalLayout(header_top=header_top, body_top=body_top, axis_y=axis_y, height=height)


def axis_block_inches(*, with_label: bool) -> float:
    """Vertical space taken by one forest axis: ticks only, or ticks plus the axis title."""
    return AXIS_INCHES if with_label else AXIS_TICKS_INCHES


def group_height(group: ContrastGroup) -> float:
    title_height = GROUP_TITLE_INCHES if group.title else 0.0
    return title_height + ROW_INCHES * len(group.rows)


def forest_scales(model: TableModel) -> dict[str, tuple[float, float]]:
    """One symmetric scale per block kind, so every estimator's forest shares an axis."""
    by_kind: dict[str, list[Interval]] = {block.kind: [] for block in model.blocks}
    for block in model.blocks:
        for group in model.groups:
            for row in group.rows:
                interval = row.intervals.get(block.key)
                if interval is not None:
                    by_kind[block.kind].append(interval)
    return {kind: forest_scale(intervals) for kind, intervals in by_kind.items()}


def forest_scale(intervals: Sequence[Interval]) -> tuple[float, float]:
    """Symmetric window around zero. Endpoints far beyond it are drawn as arrows, not stretched."""
    anchor = max((abs(interval.estimate) for interval in intervals), default=1.0)
    half_widths = [
        abs(interval.upper - interval.lower) / 2
        for interval in intervals
        if np.isfinite(interval.lower) and np.isfinite(interval.upper)
    ]
    spread = float(np.median(half_widths)) if half_widths else 0.0
    limit = max(anchor * LIMIT_HALF_WIDTH_FACTOR, CAP_CLIP_FACTOR * spread, 1e-6)
    return -limit, limit


def to_canvas_x(span: Span, scale: tuple[float, float], value: float) -> float:
    low, high = scale
    fraction = (value - low) / (high - low)
    return span.left + float(np.clip(fraction, 0.0, 1.0)) * span.width


def nice_ticks(scale: tuple[float, float]) -> list[float]:
    low, high = scale
    span = high - low
    raw_step = span / max(TICK_TARGET_COUNT - 1, 1)
    magnitude = 10 ** np.floor(np.log10(raw_step))
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiple * magnitude
        if step >= raw_step:
            break
    start = np.ceil(low / step) * step
    ticks = np.arange(start, high + step * 0.5, step)
    return [float(round(tick, 10)) for tick in ticks if low <= tick <= high]


# Drawing


def compose_subgroup_table(model: TableModel) -> Figure:
    layout = build_layout(model)
    vertical = build_vertical_layout(model)
    figure = plt.figure(figsize=(layout.width, vertical.height))
    canvas = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    canvas.set_xlim(0.0, layout.width)
    canvas.set_ylim(vertical.height, 0.0)
    canvas.axis("off")
    scales = forest_scales(model)
    draw_header(canvas, model, layout, vertical)
    draw_body(canvas, model, layout, vertical, scales)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return figure


def draw_header(canvas, model: TableModel, layout: TableLayout, vertical: VerticalLayout) -> None:
    parent_middle = vertical.header_top + HEADER_PARENT_INCHES / 2
    sub_middle = vertical.header_top + HEADER_PARENT_INCHES + HEADER_SUB_INCHES / 2
    ci_header = f"{model.ci_percent}% CI"
    draw_rule(canvas, layout, vertical.header_top, INK, 0.9)
    if layout.group is not None:
        write_text(canvas, layout.group.left, sub_middle, GROUP_HEADER, ha="left",
                   size=HEADER_FONT_SIZE, color=MUTED_INK, weight="bold")
    if layout.splits is not None:
        write_text(canvas, layout.splits.center, sub_middle, SPLITS_HEADER,
                   size=HEADER_FONT_SIZE, color=MUTED_INK, weight="bold")
    write_text(canvas, layout.patients.center, sub_middle, PATIENTS_HEADER,
               size=HEADER_FONT_SIZE, color=MUTED_INK, weight="bold")
    for columns in layout.blocks:
        write_text(canvas, columns.span.center, parent_middle, columns.block.title,
                   size=PARENT_FONT_SIZE, color=INK, weight="bold")
        draw_line(canvas, columns.span.left, columns.span.right,
                  vertical.header_top + HEADER_PARENT_INCHES, INK, 0.5)
        header_columns = (
            (columns.delta, AXIS_LABELS[columns.block.kind]),
            (columns.bounds, ci_header),
        )
        if model.include_pvalues:
            header_columns += ((columns.pvalue, P_HEADER),)
        for span, text in header_columns:
            write_text(canvas, span.center, sub_middle, text,
                       size=HEADER_FONT_SIZE, color=MUTED_INK, weight="bold")
    draw_rule(canvas, layout, vertical.body_top - TOP_PAD_INCHES, INK, 0.7)


def draw_body(
    canvas,
    model: TableModel,
    layout: TableLayout,
    vertical: VerticalLayout,
    scales: Mapping[str, tuple[float, float]],
) -> None:
    top = vertical.body_top
    for index, group in enumerate(model.groups):
        if group.title:
            if index > 0:
                draw_rule(canvas, layout, top, RULE_COLOR, 0.6)
            write_text(canvas, layout.label_left, top + GROUP_TITLE_INCHES / 2, group.title,
                       ha="left", size=HEADER_FONT_SIZE, color=INK, weight="bold")
            top += GROUP_TITLE_INCHES
        for row in group.rows:
            draw_row(canvas, model, layout, row, top, scales)
            top += ROW_INCHES
    draw_forest_axes(
        canvas,
        layout,
        scales,
        top=vertical.body_top,
        axis_y=vertical.axis_y,
        show_label=True,
    )


def draw_forest_axes(
    canvas,
    layout: TableLayout,
    scales: Mapping[str, tuple[float, float]],
    *,
    top: float,
    axis_y: float,
    show_label: bool,
) -> None:
    """One x-axis under every forest column. ``top`` is where the zero reference line starts."""
    draw_rule(canvas, layout, axis_y, INK, 0.7)
    for columns in layout.blocks:
        draw_forest_axis(
            canvas,
            columns,
            scales[columns.block.kind],
            top=top,
            axis_y=axis_y,
            show_label=show_label,
        )


def draw_row(
    canvas,
    model: TableModel,
    layout: TableLayout,
    row: SubgroupRow,
    top: float,
    scales: Mapping[str, tuple[float, float]],
) -> None:
    middle = top + ROW_INCHES / 2
    if layout.group is not None:
        write_text(canvas, layout.group.left, middle, row.group, ha="left", color=INK, weight="normal")
    if layout.splits is not None:
        write_text(canvas, layout.splits.center, middle, row.splits, color=INK, weight="normal")
    write_text(canvas, layout.patients.center, middle, row.patients, color=INK, weight="normal")
    for columns in layout.blocks:
        interval = row.intervals.get(columns.block.key)
        if interval is None:
            continue
        significant = is_significant_p_value(interval.pvalue)
        estimate_weight = "bold" if significant else "normal"
        cell = estimate_cell(interval)
        if model.highlight_significant and significant:
            highlight_right = columns.bounds.right
            if model.include_pvalues:
                highlight_right = columns.pvalue.right
            canvas.add_patch(
                Rectangle(
                    (columns.delta.left, top),
                    highlight_right - columns.delta.left,
                    ROW_INCHES,
                    facecolor=OVERALL_BAND,
                    edgecolor="none",
                    zorder=0,
                )
            )
        write_text(
            canvas, columns.delta.center, middle, cell.estimate, color=INK, weight=estimate_weight
        )
        write_text(
            canvas, columns.bounds.center, middle, cell.bounds, color=INK, weight=estimate_weight
        )
        if model.include_pvalues:
            p_weight = "bold" if significant else "normal"
            write_text(canvas, columns.pvalue.center, middle, cell.pvalue, color=INK, weight=p_weight)
        draw_interval(canvas, columns.forest, scales[columns.block.kind], middle, interval, INK)


def draw_interval(
    canvas,
    span: Span,
    scale: tuple[float, float],
    y: float,
    interval: Interval,
    color: str,
) -> None:
    low, high = scale
    left = low if not np.isfinite(interval.lower) else max(interval.lower, low)
    right = high if not np.isfinite(interval.upper) else min(interval.upper, high)
    x_left = to_canvas_x(span, scale, left)
    x_right = to_canvas_x(span, scale, right)
    canvas.plot([x_left, x_right], [y, y], color=color, linewidth=INTERVAL_WIDTH,
                solid_capstyle="butt", zorder=3)
    arrow = {"arrowstyle": "-|>", "color": color, "lw": 0.8, "mutation_scale": 6}
    if np.isfinite(interval.lower) and interval.lower < low:
        canvas.annotate("", xy=(x_left, y), xytext=(x_left + ARROW_INCHES * 2, y),
                        arrowprops=arrow, zorder=4)
    if np.isfinite(interval.upper) and interval.upper > high:
        canvas.annotate("", xy=(x_right, y), xytext=(x_right - ARROW_INCHES * 2, y),
                        arrowprops=arrow, zorder=4)
    canvas.plot(to_canvas_x(span, scale, interval.estimate), y, marker="o", markersize=MARKER_SIZE,
                color=color, zorder=5)


def draw_forest_axis(
    canvas,
    columns: BlockColumns,
    scale: tuple[float, float],
    *,
    top: float,
    axis_y: float,
    show_label: bool,
) -> None:
    span = columns.forest
    zero_x = to_canvas_x(span, scale, 0.0)
    canvas.plot([zero_x, zero_x], [top, axis_y], color=REFERENCE_COLOR,
                linestyle=(0, (2, 2)), linewidth=0.5, zorder=1)
    for tick in nice_ticks(scale):
        x = to_canvas_x(span, scale, tick)
        canvas.plot([x, x], [axis_y, axis_y + TICK_LENGTH_INCHES], color=INK, linewidth=0.6)
        canvas.text(x, axis_y + TICK_LABEL_OFFSET_INCHES, format_tick(tick), fontsize=TICK_FONT,
                    color=INK, ha="center", va="top")
    if show_label:
        canvas.text(span.center, axis_y + AXIS_LABEL_OFFSET_INCHES, AXIS_LABELS[columns.block.kind],
                    fontsize=TICK_FONT, color=MUTED_INK, ha="center", va="top")


def draw_rule(canvas, layout: TableLayout, y: float, color: str, linewidth: float) -> None:
    draw_line(canvas, layout.left, layout.right, y, color, linewidth)

