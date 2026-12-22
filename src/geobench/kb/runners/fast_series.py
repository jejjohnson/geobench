"""The fast-thermistor scenario: a series smoothed by the plan's recursion, or as one
unbroken signal, against the exact posterior from the dense covariance matrix.
"""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase

from geobench.kb.backends.numpy import series, signals
from geobench.kb.runners.rivals import RivalOutcome, planned_strategy
from geobench.worlds.referees.linear_system import run_system


SMOOTHERS = {
    "kalman_smoother": series.kalman_smoother,
    "continuous_time_smoother": signals.continuous_time_smoother,
}


def smooth_record(scenario: Entry, variant: Entry, strategy: str) -> dict[str, float]:
    """How far a smoother's estimate and its variance are from the exact ones.

    Returns:
        ``mean_gap``, the largest gap between the estimates over the exact standard
        deviation, and ``variance_gap``, the largest relative gap of the variances;
        both are cut at the scenario's ``largest_gap``, which
        stands for an estimate that ran away.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    record = {**scenario["record"], **variant.get("record", {})}
    prior = series.ExponentialCovariance(
        record["mean_K"],
        record["spread_K"] ** 2,
        record["time_scale_s"],
        (record["noise_over_spread"] * record["spread_K"]) ** 2,
    )
    count = round(record["length_s"] * record["readings_per_s"])
    times = np.arange(count) / record["readings_per_s"]
    rng = np.random.default_rng(scenario["seed"])
    # x_k = a x_{k−1} + √(s² (1 − a²)) ξ_k; the referee keeps modes in pairs, and one
    # is enough here
    kept = np.exp(-1.0 / (record["readings_per_s"] * prior.time_scale))
    modes = run_system(kept * np.eye(2), count, rng)
    state = np.sqrt(prior.variance * (1.0 - kept**2)) * modes[:, 0]
    noise = rng.normal(0.0, np.sqrt(prior.noise_variance), count)
    values = prior.mean + state + noise
    exact_mean, exact_variance = series.gaussian_process(times, values, prior)
    # a smoother that runs away is one of the outcomes this scenario is for
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean, variance = SMOOTHERS[strategy](times, values, prior)
        mean_gap = np.max(np.abs(mean - exact_mean) / np.sqrt(exact_variance))
        variance_gap = np.max(np.abs(variance / exact_variance - 1.0))
    most = scenario["expected"]["largest_gap"]
    return {
        # a gap of NaN is not below the limit, and neither is an infinite one
        name: float(gap) if gap < most else float(most)
        for name, gap in (("mean_gap", mean_gap), ("variance_gap", variance_gap))
    }


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[RivalOutcome]:
    """Run each variant with the plan's smoother, or with the one the variant names."""
    planned = planned_strategy(knowledge_base, scenario)
    expected = scenario["expected"]
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant.get("strategy", planned)
        numbers = smooth_record(scenario, variant, strategy)
        passed = (
            numbers["mean_gap"] <= expected["mean_gap"]
            and numbers["variance_gap"] <= expected["variance_gap"]
        )
        outcomes.append(
            RivalOutcome(variant["id"], variant["expect"], strategy, numbers, passed)
        )
    return outcomes
