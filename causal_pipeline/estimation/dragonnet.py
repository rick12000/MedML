"""Numerically checked training for causalml's JAX DragonNet architecture."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from causalml.inference.jax import DragonNet as CausalMLDragonNet
from causalml.inference.jax.utils import make_tarreg_loss
from flax import nnx
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_array, check_consistent_length

GRADIENT_CLIP_NORM = 1.0
ADAM_PATIENCE = 2
SGD_PATIENCE = 40


@jax.jit
def tree_is_finite(tree: nnx.State) -> jax.Array:
    return jnp.all(
        jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(tree)])
    )


@nnx.jit
def update_parameters(
    model: nnx.Module, optimizer: nnx.Optimizer, gradients: nnx.State
) -> jax.Array:
    optimizer.update(model, gradients)
    return tree_is_finite(nnx.state(model)) & tree_is_finite(nnx.state(optimizer))


class DragonNet(CausalMLDragonNet):
    """Keep the library's model and loss, with clipping and finite checkpoints."""

    def fit(
        self,
        X: np.ndarray,
        treatment: np.ndarray,
        y: np.ndarray,
        p: np.ndarray | None = None,
    ) -> DragonNet:
        self._model = None
        features = check_array(X, dtype=np.float32, input_name="DragonNet covariates")
        outcome = check_array(
            y, dtype=np.float32, ensure_2d=False, input_name="DragonNet outcome"
        )
        treatment = check_array(
            treatment,
            dtype=np.float32,
            ensure_2d=False,
            input_name="DragonNet treatment",
        )
        check_consistent_length(features, outcome, treatment)
        if outcome.ndim != 1 or treatment.ndim != 1:
            raise ValueError("DragonNet outcome and treatment must be one-dimensional.")
        if not np.array_equal(np.unique(treatment), [0.0, 1.0]):
            raise ValueError(
                "DragonNet training requires both treatment arms coded as 0 and 1."
            )
        targets = np.column_stack((outcome, treatment))
        train_X, val_X, train_y, val_y = train_test_split(
            features,
            targets,
            test_size=self.val_split,
            random_state=self.seed,
            stratify=treatment,
        )
        train_X, val_X, train_y, val_y = map(
            jnp.asarray, (train_X, val_X, train_y, val_y)
        )
        model = self._build_model(features.shape[1])
        loss_fn = (
            make_tarreg_loss(ratio=self.ratio, dragonnet_loss=self.loss_func)
            if self.targeted_reg
            else self.loss_func
        )

        def loss(
            model: nnx.Module, features: jax.Array, targets: jax.Array
        ) -> jax.Array:
            return loss_fn(targets, model(features)) + model.l2_penalty()

        @nnx.jit
        def loss_and_gradients(
            model: nnx.Module,
            features: jax.Array,
            targets: jax.Array,
        ) -> tuple[jax.Array, nnx.State, jax.Array]:
            value, gradients = nnx.value_and_grad(loss)(model, features, targets)
            finite = tree_is_finite(gradients) & jnp.isfinite(
                optax.tree.norm(gradients)
            )
            return value, gradients, finite

        validation_loss = nnx.jit(loss)
        phases = []
        if self.use_adam:
            phases.append(
                (
                    "Adam",
                    optax.adam(self.adam_learning_rate),
                    self.adam_epochs,
                    ADAM_PATIENCE,
                )
            )
        phases.append(
            (
                "SGD",
                optax.sgd(self.learning_rate, momentum=self.momentum, nesterov=True),
                self.epochs,
                SGD_PATIENCE,
            )
        )
        batch_size = min(self.batch_size, len(train_X))
        for phase, transform, epochs, patience in phases:
            optimizer = nnx.Optimizer(
                model,
                optax.chain(optax.clip_by_global_norm(GRADIENT_CLIP_NORM), transform),
                wrt=nnx.Param,
            )
            best_loss = float(validation_loss(model, val_X, val_y))
            if not np.isfinite(best_loss):
                raise ValueError(
                    f"DragonNet {phase}: non-finite initial validation loss."
                )
            # NNX state shares variables with the model until its leaves are copied.
            best_state = jax.tree.map(jnp.copy, nnx.state(model))
            no_improve = 0
            generator = np.random.default_rng(self.seed)
            for epoch in range(epochs):
                indices = generator.permutation(len(train_X))
                for start in range(0, len(train_X), batch_size):
                    batch = indices[start : start + batch_size]
                    value, gradients, finite = loss_and_gradients(
                        model, train_X[batch], train_y[batch]
                    )
                    context = f"DragonNet {phase}, epoch {epoch + 1}, batch {start // batch_size + 1}"
                    if not np.isfinite(float(value)) or not bool(finite):
                        raise ValueError(f"{context}: non-finite loss or gradients.")
                    if not bool(update_parameters(model, optimizer, gradients)):
                        raise ValueError(
                            f"{context}: non-finite parameters or optimizer state."
                        )
                value = float(validation_loss(model, val_X, val_y))
                if not np.isfinite(value):
                    raise ValueError(
                        f"DragonNet {phase}, epoch {epoch + 1}: non-finite validation loss."
                    )
                if value < best_loss:
                    best_loss = value
                    best_state = jax.tree.map(jnp.copy, nnx.state(model))
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= patience:
                    break
            nnx.update(model, best_state)
        self._model = model
        return self
