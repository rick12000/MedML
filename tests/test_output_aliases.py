"""Alias lookup leaves unmapped names unchanged and does not edit the source frame."""

from __future__ import annotations

import pandas as pd

from causal_pipeline.core.aliases import alias_label_column, resolve_alias


def test_resolve_alias_uses_the_dictionary_only_when_present() -> None:
    assert resolve_alias("creatinine_mg_per_dL", None) == "creatinine_mg_per_dL"
    mapping = {"creatinine_mg_per_dL": "Creatinine (mg/dL) [T0-48h, T0]"}
    assert resolve_alias("creatinine_mg_per_dL", mapping) == mapping["creatinine_mg_per_dL"]
    assert resolve_alias("age", mapping) == "age"


def test_alias_label_column_returns_a_copy() -> None:
    frame = pd.DataFrame({"covariate": ["age", "other"]})
    labeled = alias_label_column(frame, "covariate", {"age": "Age (y)"})
    assert frame["covariate"].tolist() == ["age", "other"]
    assert labeled["covariate"].tolist() == ["Age (y)", "other"]


def test_pipeline_config_alias_dictionary_defaults_to_none(pipeline_config_no_policy) -> None:
    assert pipeline_config_no_policy.alias_dictionary is None
