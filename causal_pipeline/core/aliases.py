"""Map code variable names to publication labels at the final output layer.

Dataframes, estimators, and files the pipeline reads back keep the original names.
Callers pass ``alias_dictionary=None`` to leave every name unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


def resolve_alias(name: str, alias_dictionary: Mapping[str, str] | None) -> str:
    """Publication label for ``name``, or ``name`` when no mapping is provided."""
    if alias_dictionary is None or name not in alias_dictionary:
        return name
    return alias_dictionary[name]


def alias_label_column(
    frame: pd.DataFrame,
    column: str,
    alias_dictionary: Mapping[str, str] | None,
) -> pd.DataFrame:
    """Copy ``frame`` with string values in ``column`` replaced by their aliases."""
    if alias_dictionary is None or column not in frame.columns:
        return frame
    labels = [
        resolve_alias(value, alias_dictionary) if isinstance(value, str) else value
        for value in frame[column].tolist()
    ]
    return frame.assign(**{column: labels})


def alias_axis_names(
    frame: pd.DataFrame,
    alias_dictionary: Mapping[str, str] | None,
) -> pd.DataFrame:
    """Copy a square name-indexed frame with column and index labels aliased."""
    if alias_dictionary is None:
        return frame
    columns = [resolve_alias(str(name), alias_dictionary) for name in frame.columns]
    labeled = frame.copy()
    labeled.columns = columns
    index_names = [str(name) for name in frame.index]
    column_names = [str(name) for name in frame.columns]
    if index_names == column_names:
        labeled.index = columns
    return labeled
