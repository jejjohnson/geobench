"""Forecasting a field from its past and scoring the forecasts against persistence,
written in NumPy as the knowledge base's notation states them.
"""

from __future__ import annotations

import dataclasses

import einx
import numpy as np
from jaxtyping import Float


@dataclasses.dataclass(frozen=True)
class LinearInverseModel:
    """A linear inverse model: the leading patterns of a record and the propagator of
    their amplitudes over the fitting lag.

    Args:
        mean: The record's mean map   [value].
        patterns: The leading EOFs, one per row.
        propagator: G(τ₀) = C(τ₀) C(0)⁻¹ of the amplitudes.
        fit_lag: τ₀, in steps of the record.
    """

    mean: Float[np.ndarray, " cell"]
    patterns: Float[np.ndarray, "mode cell"]
    propagator: Float[np.ndarray, "mode mode"]
    fit_lag: int


def linear_inverse_model(
    record: Float[np.ndarray, "time cell"], modes: int, fit_lag: int
) -> LinearInverseModel:
    """exp(L τ₀) = C(τ₀) C(0)⁻¹, C(τ) the lag-τ covariance of the EOF amplitudes z.

    z are the amplitudes of the record's leading EOFs.

    Algorithm:
        1. Remove the record's mean and take its leading EOFs by SVD.
        2. Project the record on them: z_t, one amplitude per mode.
        3. G = C(τ₀) C(0)⁻¹ from the pairs (z_t, z_{t+τ₀}), by a solve.

    Args:
        record: The maps of the past, one per time step.
        modes: The number of EOFs kept.
        fit_lag: τ₀, the lag the propagator is fitted at, in steps.

    Returns:
        The fitted model.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> record = np.cumsum(rng.standard_normal((200, 5)), axis=0)
        >>> model = linear_inverse_model(record, 3, 1)
        >>> model.propagator.shape
        (3, 3)
    """
    mean = np.mean(record, axis=0)
    anomalies = record - mean
    _, _, right = np.linalg.svd(anomalies, full_matrices=False)
    patterns = right[:modes]
    # z_t = Φ (x_t − x̄)
    amplitudes = einx.dot("time cell, mode cell -> time mode", anomalies, patterns)
    before = amplitudes[:-fit_lag]
    after = amplitudes[fit_lag:]
    # C(0) and C(τ₀)
    covariance = einx.dot("time row, time col -> row col", before, before)
    lagged = einx.dot("time row, time col -> row col", after, before)
    # G = C(τ₀) C(0)⁻¹, as the solve C(0)ᵀ Gᵀ = C(τ₀)ᵀ
    propagator = np.linalg.solve(covariance.T, lagged.T).T
    return LinearInverseModel(mean, patterns, propagator, fit_lag)


def forecast(
    model: LinearInverseModel,
    starts: Float[np.ndarray, "start cell"],
    lead: int,
) -> Float[np.ndarray, "start cell"]:
    """x̂_{t+τ} = x̄ + Φᵀ G^{τ/τ₀} Φ (x_t − x̄), from each start map.

    Raises:
        ValueError: If the lead is not a multiple of the fitting lag.

    Examples:
        >>> model = LinearInverseModel(np.zeros(2), np.eye(2), 0.5 * np.eye(2), 1)
        >>> forecast(model, np.array([[4.0, 2.0]]), 2).tolist()
        [[1.0, 0.5]]
    """
    if lead % model.fit_lag:
        raise ValueError(f"lead {lead} is not a multiple of {model.fit_lag}")
    steps = np.linalg.matrix_power(model.propagator, lead // model.fit_lag)
    anomalies = starts - model.mean
    amplitudes = einx.dot(
        "start cell, mode cell -> start mode", anomalies, model.patterns
    )
    ahead = einx.dot("start col, row col -> start row", amplitudes, steps)
    return model.mean + einx.dot(
        "start mode, mode cell -> start cell", ahead, model.patterns
    )


def fading_departure(
    record: Float[np.ndarray, "time cell"],
    starts: Float[np.ndarray, "start cell"],
    lead: int,
) -> Float[np.ndarray, "start cell"]:
    """x̂_{t+τ} = ρ x_t in each cell, ρ = Σ_t x_{t+τ} x_t / Σ_t x_t² over the record.

    Examples:
        >>> record = np.array([[4.0], [2.0], [1.0]])
        >>> fading_departure(record, np.array([[6.0]]), 1).tolist()
        [[3.0]]
    """
    before, after = record[:-lead], record[lead:]
    return starts * np.sum(before * after, axis=0) / np.sum(before**2, axis=0)


def mse_skill_score(
    forecasts: Float[np.ndarray, "*cells"],
    persisted: Float[np.ndarray, "*cells"],
    verifying: Float[np.ndarray, "*cells"],
) -> float:
    """SS = 1 − MSE(forecast) / MSE(reference); the forecast beats it when SS > 0.

    The reference is persistence for a forecast, and any baseline elsewhere.

    Examples:
        >>> truth = np.array([[1.0, 1.0]])
        >>> mse_skill_score(truth, np.zeros((1, 2)), truth)
        1.0
    """
    forecast_error = np.mean((forecasts - verifying) ** 2)
    persistence_error = np.mean((persisted - verifying) ** 2)
    return float(1.0 - forecast_error / persistence_error)
