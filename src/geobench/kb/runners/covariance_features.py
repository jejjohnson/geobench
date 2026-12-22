"""The feature scenario: a covariance along a line written with few features, by the
plan's rule and by its rivals, against the exact covariance.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import features
from geobench.kb.runners.rivals import RivalOutcome, planned_strategy
from geobench.worlds.referees.stationary_covariance import COVARIANCES


def _settings(grid: Entry) -> list[float]:
    return np.geomspace(grid["first"], grid["last"], grid["count"]).tolist()


def _candidates(
    strategy: str,
    spectrum: features.Spectrum,
    positions: Float[np.ndarray, " element"],
    count: int,
    search: Entry,
) -> Iterator[tuple[dict[str, float], Float[np.ndarray, "element feature"]]]:
    # every setting of the rule's knobs in the scenario's search, with its features
    if strategy == "midpoint_fourier_features":
        for half_width in _settings(search["half_widths"]):
            yield (
                {"half_widths": half_width},
                features.midpoint_fourier_features(
                    positions, spectrum, count, half_width
                ),
            )
    elif strategy == "hilbert_space_features":
        half_length = 0.5 * float(np.ptp(positions))
        for factor in _settings(search["box_factors"]):
            yield (
                {"box_factors": factor},
                features.hilbert_space_features(
                    positions, spectrum, count, factor * half_length
                ),
            )
    elif strategy == "bayesian_fourier_features":
        for half_width, scale in itertools.product(
            _settings(search["half_widths"]), _settings(search["quadrature_scales"])
        ):
            yield (
                {"half_widths": half_width, "quadrature_scales": scale},
                features.bayesian_fourier_features(
                    positions, spectrum, count, half_width, scale, search["jitter"]
                ),
            )
    else:
        raise KeyError(f"the feature bench has no notation of {strategy}")


def best_setting(
    scenario: Entry, variant: Entry, strategy: str
) -> tuple[dict[str, float], float]:
    """A rule's best setting, and max_ij |[Φ Φᵀ − K]_ij| there, over the variance.

    Every rule is given the settings that suit it best, found against the truth, so a
    rule loses for what it is and not for how it was tuned.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    track = {**scenario["track"], **variant.get("track", {})}
    covariance, spectrum = COVARIANCES[track["covariance"]]
    # over the length scale
    length = track["length_km"] / track["length_scale_km"]
    positions = np.linspace(0.0, length, track["points"])
    exact = covariance(positions)
    errors = (
        (setting, float(np.max(np.abs(phi @ phi.T - exact))))
        for setting, phi in _candidates(
            strategy, spectrum, positions, track["features"], scenario["search"]
        )
    )
    return min(errors, key=lambda found: found[1])


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[RivalOutcome]:
    """Run each variant with the plan's rule, or with the one the variant names."""
    planned = planned_strategy(knowledge_base, scenario)
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant.get("strategy", planned)
        _, error = best_setting(scenario, variant, strategy)
        passed = error <= scenario["expected"]["largest_error"]
        numbers = {"largest_error": error}
        outcomes.append(
            RivalOutcome(variant["id"], variant["expect"], strategy, numbers, passed)
        )
    return outcomes


def measure_errors(scenario: Entry) -> dict[str, dict[str, float]]:
    """The largest error of every rule on every variant the scenario measures."""
    variants = {variant["id"]: variant for variant in scenario["variants"]}
    return {
        strategy: {
            name: best_setting(scenario, variants[name], strategy)[1]
            for name in scenario["measure"]["variants"]
        }
        for strategy in scenario["measure"]["strategies"]
    }


def stated_variance(scenario: Entry) -> dict[str, float]:
    """What Bayesian quadrature says of its own error, beside the error it made.

    The variance is stated for an integrand of unit variance and is the same at every
    separation, so its square root is compared with the largest error.
    """
    stated = scenario["measure"]["stated"]
    covariance, spectrum = COVARIANCES[stated["covariance"]]
    positions = np.linspace(0.0, stated["length"], stated["points"])
    phi = features.bayesian_fourier_features(
        positions,
        spectrum,
        stated["features"],
        stated["half_width"],
        stated["quadrature_scale"],
        scenario["search"]["jitter"],
    )
    nodes = features.chebyshev_nodes(stated["features"], stated["half_width"])
    _, variance = features.quadrature_weights(
        nodes,
        stated["half_width"],
        stated["quadrature_scale"],
        scenario["search"]["jitter"],
    )
    error = float(np.max(np.abs(phi @ phi.T - covariance(positions))))
    # round-off can take a variance near zero below it
    return {"stated_deviation": float(np.sqrt(max(variance, 0.0))), "error": error}
