"""The hidden-path scenario: a log concentration drawn from daily counts by the plan's
sampler or by its rival, scored on how often its interval holds the truth, and on the
work an independent draw takes.
"""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.libraries import paths
from geobench.kb.runners.rivals import RivalOutcome, planned_strategy
from geobench.worlds.referees.linear_system import run_system


def _prior(series: Entry, **changes: float) -> paths.PathPrior:
    values = {
        "mean": series["log_mean"],
        "variance": series["log_variance"],
        "time_scale": series["time_scale_days"],
        "spacing": series["spacing_days"],
    }
    return paths.PathPrior(**(values | changes))


def simulate_counts(
    prior: paths.PathPrior, count: int, rng: np.random.Generator
) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """A path drawn from its prior, and a Poisson count at every time.

    Returns:
        The path about its mean, and the counts.
    """
    states = run_system(
        prior.transition, count, rng, kick=prior.kick, stationary=prior.stationary
    )
    path = states[:, 0]
    return path, rng.poisson(np.exp(prior.mean + path)).astype(float)


def _chain_seed(scenario: Entry, index: int) -> int:
    # a chain of its own for every record, from the scenario's one seed
    sequence = np.random.SeedSequence([scenario["seed"], index])
    return int(sequence.generate_state(1)[0])


def draw_paths(
    counts: Float[np.ndarray, " time"],
    prior: paths.PathPrior,
    strategy: str,
    settings: Entry,
    seed: int,
) -> paths.PathDraws:
    """Draws of the path by one strategy, with the scenario's settings for it.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    samplers = {
        "hamiltonian_path_sampler": paths.hamiltonian_path_sampler,
        "auxiliary_kalman_sampler": paths.auxiliary_kalman_sampler,
    }
    return samplers[strategy](counts, prior, seed=seed, **settings[strategy])


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[RivalOutcome]:
    """Run each variant over the scenario's records, and count the days held."""
    planned = planned_strategy(knowledge_base, scenario)
    series, expected = scenario["series"], scenario["expected"]
    tail = 50.0 * (1.0 - expected["interval"])
    # every variant sees the same records
    rng = np.random.default_rng(scenario["seed"])
    records = [
        simulate_counts(_prior(series), series["days"], rng)
        for _ in range(series["records"])
    ]
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant.get("strategy", planned)
        prior = _prior(series, **variant.get("assumed", {}))
        held = []
        for index, (path, counts) in enumerate(records):
            seed = _chain_seed(scenario, index)
            drawn = draw_paths(counts, prior, strategy, scenario["samplers"], seed)
            low, high = np.percentile(drawn.paths, [tail, 100.0 - tail], axis=0)
            held.append(np.mean((path >= low) & (path <= high)))
        coverage = float(np.mean(held))
        passed = abs(coverage - expected["interval"]) <= expected["coverage_tolerance"]
        numbers = {"coverage": coverage}
        outcomes.append(
            RivalOutcome(variant["id"], variant["expect"], strategy, numbers, passed)
        )
    return outcomes


def measure_draws(scenario: Entry) -> dict[str, dict[int, dict[str, float]]]:
    """What an independent draw costs each sampler, by the length of the series.

    Returns:
        By strategy and number of days: ``draws_per_thousand_passes``, the effective
        draws at the median day for a thousand runs through the series;
        ``worst_day_draws``, the same at the day with the fewest; and
        ``steps_per_draw``, the sampler's own steps for one effective draw at the
        median day. The warm-up is left out.
    """
    measure = scenario["measure"]
    prior = _prior(scenario["series"])
    seed = _chain_seed(scenario, 0)
    found: dict[str, dict[int, dict[str, float]]] = {}
    for days in measure["days"]:
        rng = np.random.default_rng(scenario["seed"])
        _, counts = simulate_counts(prior, days, rng)
        for strategy in measure["strategies"]:
            drawn = draw_paths(counts, prior, strategy, scenario["samplers"], seed)
            by_day = paths.effective_draws(drawn.paths)
            effective = float(np.median(by_day))
            found.setdefault(strategy, {})[days] = {
                "draws_per_thousand_passes": 1000.0 * effective / drawn.passes,
                "worst_day_draws": 1000.0 * float(np.min(by_day)) / drawn.passes,
                "steps_per_draw": drawn.steps / effective,
            }
    return found
