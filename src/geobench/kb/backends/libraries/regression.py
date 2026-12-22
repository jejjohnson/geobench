"""Regression by a small network, with scikit-learn as the knowledge base's notation
states it.

scikit-learn is imported inside the function, so this module loads in every
environment; the strategy runs in the ``libraries`` one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from jaxtyping import Float


def multilayer_perceptron_regression(
    train_inputs: Float[np.ndarray, "sample feature"],
    train_targets: Float[np.ndarray, " sample"],
    inputs: Float[np.ndarray, "query feature"],
    settings: Mapping[str, Any],
) -> Float[np.ndarray, "seed query"]:
    """ŷ = W_L σ(⋯ σ(W₁ x + b₁) ⋯) + b_L, σ the rectifier, fitted by Adam.

    The loss of a batch of B samples is (‖y − ŷ‖² + λ Σ_l ‖W_l‖²) / (2 B), and the
    passes over the samples stop when it stops falling. One network per seed,
    fitted side by side on the machine's cores.

    Args:
        train_inputs: X, standardised by the caller.
        train_targets: y, standardised by the caller.
        inputs: X_*, the rows to predict at.
        settings: ``hidden_layers`` (the width of each), ``learning_rate``,
            ``batch_size`` B, ``weight_penalty`` λ, ``tolerance`` of the loss,
            ``passes_at_most``, and ``seeds``, one for each network's starting weights
            and batches.

    Returns:
        ŷ of each network.
    """
    import joblib
    from sklearn.neural_network import MLPRegressor

    def fit(seed: int) -> Float[np.ndarray, " query"]:
        network = MLPRegressor(
            hidden_layer_sizes=tuple(settings["hidden_layers"]),
            learning_rate_init=settings["learning_rate"],
            batch_size=settings["batch_size"],
            alpha=settings["weight_penalty"],
            tol=settings["tolerance"],
            max_iter=settings["passes_at_most"],
            random_state=seed,
        )
        return network.fit(train_inputs, train_targets).predict(inputs)

    calls = [joblib.delayed(fit)(seed) for seed in settings["seeds"]]
    return np.stack(joblib.Parallel(n_jobs=-1)(calls))
