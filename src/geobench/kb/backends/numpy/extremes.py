"""Extremes, written with NumPy and SciPy as the knowledge base's notation states them:
the fits of the largest value of a year, of the peaks over a threshold and of a
lognormal cut off at one, the return period, and the probability ratio between two
climates."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from jaxtyping import Bool, Float
from scipy import optimize, special, stats


# A negative log-likelihood 𝒥(θ), infinite where θ is not allowed.
Cost = Callable[[Float[np.ndarray, " param"]], float]


def gev_probability_ratio(
    parameters: Float[np.ndarray, "draw param"],
    level: float,
    now: float,
    then: float,
) -> Float[np.ndarray, " draw"]:
    """PR = p₁ / p₀, p_k = 1 − G(z; μ₀ + μ₁ u_k, σ, ξ), for each draw of (μ₀, μ₁, σ, ξ).

    SciPy's genextreme takes c = −ξ. A draw for which the level is beyond the upper
    end of the cooler climate's distribution has p₀ = 0 and an infinite ratio.

    Args:
        parameters: Draws of (μ₀, μ₁, σ, ξ).
        level: z, the level reached   [value].
        now: u₁, the covariate of the climate it was reached in.
        then: u₀, the covariate of the climate it is compared with.

    Returns:
        PR for each draw.

    Examples:
        >>> gumbel = np.array([[0.0, 1.0, 1.0, 0.0]])
        >>> ratio = gev_probability_ratio(gumbel, 5.0, 1.0, 0.0)
        >>> bool(np.isclose(ratio[0], (1 - np.exp(-np.exp(-4.0)))
        ...                 / (1 - np.exp(-np.exp(-5.0)))))
        True
    """
    location, slope, scale, shape = parameters.T
    # p_k = 1 − G(z; μ₀ + μ₁ u_k, σ, ξ)
    now_chance = stats.genextreme.sf(
        level, -shape, loc=location + slope * now, scale=scale
    )
    then_chance = stats.genextreme.sf(
        level, -shape, loc=location + slope * then, scale=scale
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(then_chance > 0.0, now_chance / then_chance, np.inf)


def l_moments_fit(
    sample: Float[np.ndarray, " sample"],
) -> Float[np.ndarray, " param"]:
    """(μ, σ, ξ) of the GEV whose first three L-moments are the sample's.

    k = 7.8590 c + 2.9554 c², c = 2 / (3 + t₃) − ln 2 / ln 3, t₃ = l₃ / l₂; then
    σ = l₂ k / ((1 − 2⁻ᵏ) Γ(1 + k)), μ = l₁ − σ (1 − Γ(1 + k)) / k and ξ = −k.

    Args:
        sample: x, the yearly maxima   [value].

    References:
        Hosking, Wallis and Wood (1985), Technometrics 27, 251-261.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> x = stats.genextreme.rvs(0.2, 38.0, 1.5, size=20000, random_state=rng)
        >>> bool(np.allclose(l_moments_fit(x), [38.0, 1.5, -0.2], atol=0.05))
        True
    """
    size = sample.size
    ordered = np.sort(sample)
    rank = np.arange(size)
    # b_r = (1 / n) Σ_i x_(i) Π_{j=1}^{r} (i − j) / (n − j), i counted from 1
    b0 = np.mean(ordered)
    b1 = np.mean(ordered * rank / (size - 1))
    b2 = np.mean(ordered * rank * (rank - 1) / ((size - 1) * (size - 2)))
    l1, l2, l3 = b0, 2.0 * b1 - b0, 6.0 * b2 - 6.0 * b1 + b0
    c = 2.0 / (3.0 + l3 / l2) - np.log(2.0) / np.log(3.0)
    k = 7.8590 * c + 2.9554 * c**2
    gamma = special.gamma(1.0 + k)
    scale = l2 * k / ((1.0 - 2.0 ** (-k)) * gamma)
    location = l1 - scale * (1.0 - gamma) / k
    return np.array([location, scale, -k])


def gev_cost(
    maxima: Float[np.ndarray, " year"], covariate: Float[np.ndarray, " year"]
) -> Cost:
    """𝒥(θ) = −Σ_i log g(x_i; μ₀ + μ₁ u_i, σ, ξ), θ = (μ₀, μ₁, σ, ξ), g the GEV density.

    Below ξ = −1 the likelihood has no maximum, so it is not allowed there.

    Args:
        maxima: x, one maximum a year   [value].
        covariate: u, the covariate of each year   [covariate].

    Examples:
        >>> cost = gev_cost(np.array([0.0]), np.array([0.0]))
        >>> # the Gumbel at its mode: log g = −1
        >>> round(cost(np.array([0.0, 0.0, 1.0, 0.0])), 6)
        1.0
    """

    def cost(parameters: Float[np.ndarray, " param"]) -> float:
        location, slope, scale, shape = parameters
        if scale <= 0.0 or shape <= -1.0:
            return np.inf
        centre = location + slope * covariate
        density = stats.genextreme.logpdf(maxima, -shape, loc=centre, scale=scale)
        return -float(np.sum(density))

    return cost


def peak_rate_cost(
    peak_covariate: Float[np.ndarray, " peak"],
    watched_covariate: Float[np.ndarray, " time"],
    step: float,
) -> Cost:
    """𝒥(β) = −Σ_i (β₀ + β₁ u_i) + Σ_t exp(β₀ + β₁ u_t) Δt, peaks as a Poisson process.

    Args:
        peak_covariate: u_i, the covariate of each peak   [covariate].
        watched_covariate: u_t, that of every step a peak could have been seen in.
        step: Δt, the length of a step   [time].

    Examples:
        >>> cost = peak_rate_cost(np.zeros(3), np.zeros(4), 0.5)
        >>> # three peaks in two years: the best rate is 1.5 a year
        >>> bool(cost(np.array([np.log(1.5), 0.0])) < cost(np.array([0.5, 0.0])))
        True
    """

    def cost(parameters: Float[np.ndarray, " param"]) -> float:
        intercept, slope = parameters
        with np.errstate(over="ignore"):
            expected = step * np.sum(np.exp(intercept + slope * watched_covariate))
        return float(expected - np.sum(intercept + slope * peak_covariate))

    return cost


def excess_cost(excess: Float[np.ndarray, " peak"]) -> Cost:
    """𝒥(σ, ξ) = −Σ_i log h(z_i; σ, ξ), h the generalised Pareto density of the excess.

    Below ξ = −1 the likelihood has no maximum, so it is not allowed there.

    Examples:
        >>> # ξ = 0 is the exponential: −log h(0; 1, 0) = 0
        >>> abs(excess_cost(np.zeros(1))(np.array([1.0, 0.0])))
        0.0
    """

    def cost(parameters: Float[np.ndarray, " param"]) -> float:
        scale, shape = parameters
        if scale <= 0.0 or shape <= -1.0:
            return np.inf
        return -float(np.sum(stats.genpareto.logpdf(excess, shape, scale=scale)))

    return cost


def cut_lognormal_log_density(
    values: Float[np.ndarray, " value"], lower: float, centre: float, spread: float
) -> Float[np.ndarray, " value"]:
    """log p(x | x > u) of a lognormal: log φ((log x − m) / s) − log (s x P(x > u)).

    Args:
        values: x, above u   [value].
        lower: u, where it is cut off; 0 for the whole lognormal   [value].
        centre: m, the mean of log x.
        spread: s, the standard deviation of log x.

    Examples:
        >>> # cut at its median, the density doubles
        >>> x = np.array([2.0])
        >>> cut = cut_lognormal_log_density(x, 1.0, 0.0, 1.0)
        >>> whole = cut_lognormal_log_density(x, 0.0, 0.0, 1.0)
        >>> float(np.exp(cut - whole).round(6)[0])
        2.0
    """
    logs = np.log(values)
    above = stats.norm.logsf(np.log(lower), centre, spread) if lower > 0.0 else 0.0
    return stats.norm.logpdf(logs, centre, spread) - logs - above


def cut_lognormal_cost(values: Float[np.ndarray, " value"], lower: float) -> Cost:
    """𝒥(m, s) = −Σ_i log p(x_i | x_i > u; m, s), p a lognormal cut off at u.

    Examples:
        >>> # with nothing cut off, the best fit is the mean and the spread of log x
        >>> cost = cut_lognormal_cost(np.exp(np.array([-1.0, 1.0])), 0.0)
        >>> cost(np.array([0.0, 1.0])) < cost(np.array([0.1, 1.1]))
        True
    """

    def cost(parameters: Float[np.ndarray, " param"]) -> float:
        centre, spread = parameters
        if spread <= 0.0:
            return np.inf
        density = cut_lognormal_log_density(values, lower, centre, spread)
        return -float(np.sum(density))

    return cost


def maximum_likelihood(
    cost: Cost, start: Float[np.ndarray, " param"]
) -> Float[np.ndarray, " param"]:
    """θ̂ = argmin_θ 𝒥(θ), by the Nelder-Mead simplex.

    The simplex needs no gradient, so the edge of a bounded distribution's support,
    where 𝒥 jumps to infinity, does not stop it.

    Raises:
        RuntimeError: If the search does not settle.

    Examples:
        >>> cost = lambda theta: float(np.sum((theta - np.array([1.0, 2.0])) ** 2))
        >>> maximum_likelihood(cost, np.array([0.5, 0.5])).round(4).tolist()
        [1.0, 2.0]
    """
    budget = 2000 * start.size
    options = {"xatol": 1e-8, "fatol": 1e-8, "maxiter": budget, "maxfev": budget}
    # restarted once from where it stopped: a simplex can shrink before the minimum
    first = optimize.minimize(cost, start, method="Nelder-Mead", options=options)
    found = optimize.minimize(cost, first.x, method="Nelder-Mead", options=options)
    if not found.success:
        raise RuntimeError(f"the likelihood fit did not settle: {found.message}")
    return found.x


def laplace_draws(
    cost: Cost,
    estimate: Float[np.ndarray, " param"],
    draws: int,
    rng: np.random.Generator,
) -> Float[np.ndarray, "draw param"]:
    """θ_k ~ 𝒩(θ̂, (∇²𝒥(θ̂))⁻¹), the large-sample error of a likelihood fit.

    The Hessian is by central differences.

    Args:
        cost: 𝒥.
        estimate: θ̂, its minimum.
        draws: K.
        rng: The generator the scenario's seed made.

    Examples:
        >>> # 𝒥 = 2 θ² has curvature 4, so a spread of 1/2
        >>> cost = lambda theta: float(2.0 * theta[0] ** 2)
        >>> rng = np.random.default_rng(0)
        >>> bool(abs(laplace_draws(cost, np.zeros(1), 4000, rng).std() - 0.5) < 0.03)
        True
    """
    size = estimate.size
    steps = np.diag(1e-4 * np.maximum(np.abs(estimate), 1e-1))
    hessian = np.empty((size, size))
    for row in range(size):
        for col in range(size):
            up, across = steps[row], steps[col]
            # ∂²𝒥/∂θ_i∂θ_j ≈ [𝒥(++) − 𝒥(+−) − 𝒥(−+) + 𝒥(−−)] / (4 h_i h_j)
            change = (
                cost(estimate + up + across)
                - cost(estimate + up - across)
                - cost(estimate - up + across)
                + cost(estimate - up - across)
            )
            hessian[row, col] = change / (4.0 * up[row] * across[col])
    return rng.multivariate_normal(estimate, np.linalg.inv(hessian), size=draws)


def runs_declustering(
    marked: Bool[np.ndarray, " step"],
    values: Float[np.ndarray, " step"],
    separation: int,
) -> Float[np.ndarray, " kept"]:
    """The step of the largest value of each run of marked steps.

    A run ends where at least s unmarked steps come before the next marked one.

    Args:
        marked: b_t, whether each step is above the threshold.
        values: x_t   [value].
        separation: s.

    Returns:
        The index t*_r of each run's peak, the first on a tie.

    Examples:
        >>> hot = np.array([True, True, False, True, False, False, True])
        >>> x = np.array([1.0, 3.0, 0.0, 5.0, 0.0, 0.0, 2.0])
        >>> runs_declustering(hot, x, 1).tolist()
        [1, 3, 6]
        >>> runs_declustering(hot, x, 2).tolist()
        [3, 6]
    """
    steps = np.flatnonzero(marked)
    # a new run starts where the unmarked steps in between number s or more
    breaks = np.flatnonzero(np.diff(steps) - 1 >= separation) + 1
    runs = [run for run in np.split(steps, breaks) if run.size]
    return np.array([run[np.argmax(values[run])] for run in runs], dtype=int)


def gpd_poisson_return_period(
    parameters: Float[np.ndarray, "draw param"],
    threshold: float,
    level: float,
    covariate: Float[np.ndarray, " epoch"],
) -> Float[np.ndarray, "draw epoch"]:
    """R_t = 1 / (exp(β₀ + β₁ u_t) [1 + ξ (z − z₀) / σ]₊^(−1/ξ)), for each draw.

    Args:
        parameters: Draws of (β₀, β₁, σ, ξ).
        threshold: z₀, the level the peaks are taken over   [value].
        level: z, the level reached   [value].
        covariate: u_t, the times asked about   [covariate].

    Returns:
        The return period, infinite for a level beyond the end of the distribution.

    Examples:
        >>> # one peak a year, exponential excess: e years to pass one scale more
        >>> period = gpd_poisson_return_period(
        ...     np.array([[0.0, 0.0, 1.0, 0.0]]), 35.0, 36.0, np.zeros(1))
        >>> bool(np.isclose(period[0, 0], np.e))
        True
    """
    intercept, slope, scale, shape = parameters.T
    # ρ_t = exp(β₀ + β₁ u_t)
    rate = np.exp(np.expand_dims(intercept, 1) + np.outer(slope, covariate))
    passed = stats.genpareto.sf(level - threshold, shape, scale=scale)
    with np.errstate(divide="ignore"):
        return 1.0 / (rate * np.expand_dims(passed, 1))


@dataclasses.dataclass(frozen=True)
class SizeFit:
    """A distribution fitted to the sizes above a threshold.

    Args:
        log_density: log p(x | x > u) of a size x above the threshold u.
        share_above: P(X > x | X > u).
        no_maximum: Whether the likelihood still grows at the edge of the family.
        shape: The shape ξ of a generalised Pareto distribution, NaN for another.
    """

    log_density: Callable[[np.ndarray], np.ndarray]
    share_above: Callable[[float], float]
    no_maximum: bool = False
    shape: float = np.nan


def fit_pareto(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The generalised Pareto distribution of x − u, by maximum likelihood.

    Below a shape of −1 the likelihood of any sample has no bound, so the cost allows
    none. At −1 it is that of sizes spread evenly up to the largest one, and where this
    edge fits better than what the search found, no shape above it is best.
    """
    excess = sizes - threshold
    unit = float(np.mean(excess))
    cost = excess_cost(excess / unit)
    scale, shape = maximum_likelihood(cost, np.array([1.0, 0.1]))
    edge = excess.size * np.log(np.max(excess) / unit)
    found = stats.genpareto(shape, loc=threshold, scale=scale * unit)
    return SizeFit(
        found.logpdf,
        lambda x: float(found.sf(x)),
        # to the precision the search stops at
        bool(edge < cost(np.array([scale, shape])) + 1e-6),
        float(shape),
    )


def fit_exponential(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The exponential distribution of x − u, whose best scale is the mean."""
    found = stats.expon(loc=threshold, scale=np.mean(sizes - threshold))
    return SizeFit(found.logpdf, lambda x: float(found.sf(x)))


def fit_lognormal(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The lognormal cut off at u, by maximum likelihood.

    As its centre moves down and its spread grows, a cut lognormal becomes the power
    law α uᵅ x^(−α−1). Where that limit fits better than every lognormal, none is best.
    """
    logs = np.log(sizes)
    cost = cut_lognormal_cost(sizes, threshold)
    centre, spread = maximum_likelihood(cost, np.array([np.mean(logs), np.std(logs)]))
    start = np.log(threshold) if threshold > 0.0 else -np.inf
    # α̂ = 1 / mean log(x / u), so that −log likelihood = Σ_i (log x_i − log α̂ + 1)
    steepness = 1.0 / np.mean(logs - start)
    limit = np.sum(logs - np.log(steepness) + 1.0) if threshold > 0.0 else np.inf
    # log x is normal, cut off at log u
    above = stats.truncnorm((start - centre) / spread, np.inf, centre, spread)

    return SizeFit(
        lambda x: cut_lognormal_log_density(x, threshold, centre, spread),
        lambda x: float(above.sf(np.log(x))),
        # to the precision the search stops at
        bool(limit < cost(np.array([centre, spread])) + 1e-6),
    )
