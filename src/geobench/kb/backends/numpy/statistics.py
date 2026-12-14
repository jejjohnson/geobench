"""Curves and tests on yes-or-no outcomes, written in NumPy as the knowledge base's
notation states them: the ratio a curve is fitted on, the logistic and binned curves,
and the paired and unpaired tests of two detectors.
"""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Bool, Float
from scipy import stats


def elementwise_ratio(
    numerator: Float[np.ndarray, " element"], denominator: Float[np.ndarray, " element"]
) -> Float[np.ndarray, " element"]:
    """r_i = a_i / b_i.

    Examples:
        >>> elementwise_ratio(np.array([10.0, 30.0]), np.array([2.0, 5.0])).tolist()
        [5.0, 6.0]
    """
    return numerator / denominator


def logistic_regression(
    outcome: Float[np.ndarray, " sample"],
    predictor: Float[np.ndarray, " sample"],
    iterations: int,
) -> Float[np.ndarray, " param"]:
    """β̂ = argmax_β Σ_i [d_i log P(r_i) + (1 − d_i) log(1 − P(r_i))].

    P(r) = σ(β₀ + β₁ log r), the logistic curve of log r.

    Algorithm:
        1. Build the design X = [1, log r].
        2. Take I Newton steps from β = 0: β ← β + (Xᵀ W X)⁻¹ Xᵀ (d − P), with
           W = diag(P (1 − P)), as statsmodels' ``fit(method="newton")`` does.

    Args:
        outcome: d, 1 where the outcome happened.
        predictor: r, the predictor, positive.
        iterations: I, the number of Newton steps.

    Returns:
        β̂ = (β₀, β₁).

    Raises:
        numpy.linalg.LinAlgError: If the outcomes separate perfectly, so that the
            curvature is singular and no finite β̂ exists.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> r = rng.uniform(0.5, 20.0, 4000)
        >>> chance = 1 / (1 + np.exp(-(-3.0 + 2.0 * np.log(r))))
        >>> d = (rng.random(4000) < chance).astype(float)
        >>> bool(np.allclose(logistic_regression(d, r, 25), [-3.0, 2.0], atol=0.3))
        True
    """
    log_predictor = np.log(predictor)
    # X = [1, log r]
    design = np.column_stack([np.ones_like(log_predictor), log_predictor])
    weights = np.zeros(2)
    for _ in range(iterations):
        # P = σ(X β); a far tail overflows exp to inf, which σ reads as 0
        with np.errstate(over="ignore"):
            chance = 1.0 / (1.0 + np.exp(-(design @ weights)))
        # g = Xᵀ (d − P)
        gradient = einx.dot("sample param, sample -> param", design, outcome - chance)
        # H = Xᵀ diag(P (1 − P)) X
        spread = chance * (1.0 - chance)
        weighted = einx.multiply("sample col, sample -> sample col", design, spread)
        curvature = einx.dot("sample row, sample col -> row col", design, weighted)
        # β ← β + H⁻¹ g
        weights = weights + np.linalg.solve(curvature, gradient)
    return weights


def logistic_curve(
    weights: Float[np.ndarray, " param"], predictor: Float[np.ndarray, " point"]
) -> Float[np.ndarray, " point"]:
    """P(r) = 1 / (1 + exp(−(β₀ + β₁ log r))), the curve a logistic fit gives.

    Examples:
        >>> logistic_curve(np.array([0.0, 1.0]), np.array([1.0])).tolist()
        [0.5]
    """
    linear = weights[0] + weights[1] * np.log(predictor)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-linear))


def binned_detection_fraction(
    predictor: Float[np.ndarray, " sample"],
    outcome: Float[np.ndarray, " sample"],
    bins: Float[np.ndarray, " edge"] | int,
) -> Float[np.ndarray, " bin"]:
    """P̂_k = Σ_{i ∈ bin k} d_i / n_k, the share of detections in each bin of r.

    A bin with no sample divides zero by zero; the caller says what that means.

    Examples:
        >>> predictor = np.array([0.1, 0.2, 0.7])
        >>> outcome = np.array([1, 0, 1])
        >>> bins = np.array([0.0, 0.5, 1.0])
        >>> binned_detection_fraction(predictor, outcome, bins).tolist()
        [0.5, 1.0]
    """
    counts, edges = np.histogram(predictor, bins)
    hits = np.histogram(predictor[outcome == 1], edges)[0]
    return hits / counts


def binned_curve(
    predictor: Float[np.ndarray, " sample"],
    outcome: Float[np.ndarray, " sample"],
    bins: int,
    points: Float[np.ndarray, " point"],
) -> Float[np.ndarray, " point"]:
    """P̂_k = Σ_{i ∈ bin k} d_i / n_k over equal bins of r, read at each point's bin.

    A point outside the bins, or in a bin with no sample, reads NaN: the binned curve
    says nothing there.

    Examples:
        >>> r = np.array([1.0, 2.0, 3.0, 4.0])
        >>> d = np.array([0.0, 0.0, 1.0, 1.0])
        >>> binned_curve(r, d, 2, np.array([1.5, 3.5, 9.0])).tolist()
        [0.0, 1.0, nan]
    """
    edges = np.histogram_bin_edges(predictor, bins)
    # an empty bin reads NaN, as the docstring says
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = binned_detection_fraction(predictor, outcome, edges)
    which = np.searchsorted(edges, points, side="right") - 1
    # the last edge belongs to the last bin, as np.histogram counts it
    which = np.where(points == edges[-1], bins - 1, which)
    inside = (which >= 0) & (which < bins)
    return np.where(inside, shares[np.clip(which, 0, bins - 1)], np.nan)


def mcnemar_test(
    first_correct: Bool[np.ndarray, " sample"],
    second_correct: Bool[np.ndarray, " sample"],
    significance: float,
    continuity_correction: bool,
) -> bool:
    """Whether the first classifier is right more often than the second, paired.

    b = #{first right, second wrong}, c = #{first wrong, second right};
    χ² = (|b − c| − 1)² / (b + c); the first is better when χ² > χ²₁(1 − α) and b > c.

    Examples:
        >>> first = np.array([True] * 30 + [False] * 2 + [True] * 50)
        >>> second = np.array([False] * 30 + [True] * 2 + [True] * 50)
        >>> mcnemar_test(first, second, 0.05, True)
        True
        >>> mcnemar_test(second, first, 0.05, True)
        False
    """
    first_only = int(np.sum(first_correct & ~second_correct))
    second_only = int(np.sum(~first_correct & second_correct))
    disagreements = first_only + second_only
    if disagreements == 0:
        return False
    correction = 1.0 if continuity_correction else 0.0
    # χ² = (|b − c| − 1)² / (b + c)
    excess = max(abs(first_only - second_only) - correction, 0.0)
    statistic = excess**2 / disagreements
    limit = stats.chi2.ppf(1.0 - significance, 1)
    return bool(statistic > limit and first_only > second_only)


def two_proportion_z_test(
    first_correct: Bool[np.ndarray, " sample"],
    second_correct: Bool[np.ndarray, " sample"],
    significance: float,
) -> bool:
    """Whether the first is right more often, treating the two samples as unpaired.

    p̂ = (x₁ + x₂) / (n₁ + n₂); z = (p̂₁ − p̂₂) / √(p̂ (1 − p̂) (1/n₁ + 1/n₂)); the first is
    better when |z| > z(1 − α/2) and p̂₁ > p̂₂.

    Examples:
        >>> first = np.array([True] * 90 + [False] * 10)
        >>> second = np.array([True] * 60 + [False] * 40)
        >>> two_proportion_z_test(first, second, 0.05)
        True
        >>> two_proportion_z_test(first, first, 0.05)
        False
    """
    count = first_correct.size
    first_share = np.mean(first_correct)
    second_share = np.mean(second_correct)
    # p̂ = (x₁ + x₂) / (n₁ + n₂)
    pooled = (first_share + second_share) / 2.0
    scale = np.sqrt(pooled * (1.0 - pooled) * (2.0 / count))
    if scale == 0.0:
        return False
    z = (first_share - second_share) / scale
    limit = stats.norm.ppf(1.0 - significance / 2.0)
    return bool(abs(z) > limit and first_share > second_share)
