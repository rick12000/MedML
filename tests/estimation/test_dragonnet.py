from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

pytest.importorskip("causalml.inference.jax")

from causalml.inference.jax.utils import make_tarreg_loss
from causal_pipeline.estimation.dragonnet import DragonNet


@pytest.mark.parametrize("outcome_scale", [0.0, 1.0, 100.0])
@pytest.mark.parametrize("learning_rate", [1e-5, 10.0])
@pytest.mark.parametrize("use_adam", [False, True])
def test_dragonnet_training_keeps_the_best_finite_model(
    outcome_scale: float, learning_rate: float, use_adam: bool
) -> None:
    generator = np.random.default_rng(7)
    features = generator.normal(size=(64, 3))
    treatment = np.tile([0, 1], 32)
    outcome = outcome_scale * (features[:, 0] + treatment)
    initial = DragonNet(neurons_per_layer=8, adam_epochs=0, epochs=0, verbose=False)
    initial.fit(features, treatment=treatment, y=outcome)
    trained = DragonNet(
        neurons_per_layer=8,
        use_adam=use_adam,
        adam_epochs=2,
        epochs=1,
        learning_rate=learning_rate,
        verbose=False,
    )
    trained.fit(features, treatment=treatment, y=outcome)
    predictions = trained.predict(features)
    assert predictions.shape == (64, 4)
    assert np.isfinite(predictions).all()
    _, validation = train_test_split(
        np.arange(64),
        test_size=trained.val_split,
        random_state=trained.seed,
        stratify=treatment,
    )
    targets = np.column_stack((outcome, treatment))[validation]
    loss = make_tarreg_loss()
    before = float(
        loss(targets, initial.predict(features[validation]))
        + initial._model.l2_penalty()
    )
    after = float(loss(targets, predictions[validation]) + trained._model.l2_penalty())
    assert after <= before
    if not use_adam and learning_rate == 10.0 and outcome_scale == 0.0:
        np.testing.assert_array_equal(predictions, initial.predict(features))


def test_dragonnet_rejects_nonfinite_training_without_publishing_a_model() -> None:
    features = np.ones((20, 2))
    treatment = np.tile([0, 1], 10)
    model = DragonNet(neurons_per_layer=8, adam_epochs=1, epochs=1, verbose=False)
    with pytest.raises(ValueError, match="non-finite initial validation loss"):
        model.fit(features, treatment=treatment, y=np.full(20, 1e30))
    with pytest.raises(RuntimeError, match="Call fit"):
        model.predict(features)


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
@pytest.mark.parametrize("field", ["covariates", "outcome"])
def test_dragonnet_rejects_nonfinite_inputs(invalid: float, field: str) -> None:
    features = np.ones((20, 2))
    outcome = np.ones(20)
    if field == "covariates":
        features[0, 0] = invalid
    else:
        outcome[0] = invalid
    model = DragonNet(neurons_per_layer=8, verbose=False)
    with pytest.raises(ValueError, match=f"DragonNet {field}"):
        model.fit(features, treatment=np.tile([0, 1], 10), y=outcome)
