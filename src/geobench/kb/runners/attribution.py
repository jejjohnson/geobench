"""The attribution scenario: records of a region's hottest day a year drawn from a GEV
whose location moves with the global mean temperature, and how often the plan's interval
for the probability ratio of the last year's maximum holds the true ratio.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase

from geobench.kb.backends.numpy import extremes
from geobench.worlds.referees import generalised_extreme_value


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How often a variant's intervals held the true probability ratio.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        coverage: Share of the records whose interval held the true ratio.
        records: Number of simulated records.
        passed: Whether ``coverage`` reaches the scenario's limit.
        errors: log(median PR̂) − log(PR) in each record.
    """

    variant: str
    expect: str
    coverage: float
    records: int
    passed: bool
    errors: tuple[float, ...] = ()

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        return (
            f"interval held the ratio in {self.coverage:.0%} of {self.records} records"
        )

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "coverage": self.coverage,
            "median_log_error": float(np.median(self.errors)),
            "records": float(self.records),
        }


def _gev_truth(scenario: Entry, variant: Entry) -> dict:
    """The parameters of the referee's GEV, the variant's over the scenario's."""
    truth = {**scenario["truth"], **variant.get("truth", {})}
    names = ("location", "slope", "curvature", "scale", "shape")
    return {name: truth[name] for name in names}


def draw_record(
    scenario: Entry, variant: Entry, years: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One record: the covariate rising linearly with noise, and one GEV maximum a
    year with location μ₀ + μ₁ u + μ₂ u².

    Returns:
        The maxima   [°C] and the covariate   [°C].
    """
    truth = {**scenario["truth"], **variant.get("truth", {})}
    rng = np.random.default_rng(seed)
    start, end = truth["covariate_range"]
    # u_i rises linearly, with year-to-year noise
    trend = np.linspace(start, end, years)
    noise = truth["covariate_noise"] * rng.standard_normal(years)
    covariate = trend + noise
    maxima = generalised_extreme_value.draw_maxima(
        covariate, **_gev_truth(scenario, variant), rng=rng
    )
    return maxima, covariate


def true_ratio(
    scenario: Entry, variant: Entry, level: float, now: float, then: float
) -> float:
    """PR = p₁ / p₀ under the truth's own location, μ₀ + μ₁ u + μ₂ u²."""
    parameters = _gev_truth(scenario, variant)
    now_chance = generalised_extreme_value.exceedance_probability(
        level, now, **parameters
    )
    then_chance = generalised_extreme_value.exceedance_probability(
        level, then, **parameters
    )
    return now_chance / then_chance if then_chance > 0.0 else float("inf")


def selected_plan(knowledge_base: KnowledgeBase, scenario: Entry) -> tuple[str, ...]:
    """The best feasible plan for the sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies


def run_variant(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    variant: Entry,
    sample: Callable[..., np.ndarray],
) -> Outcome:
    """Fit every record of a variant, read the ratio, and count the intervals that hold
    the truth. K and L come from the clause's binding of the sampler."""
    binding = knowledge_base["fit_maxima_against_warming"]["bindings"][
        "posterior_sampling"
    ]
    draws, steps = binding["sizes"]["K"], binding["sizes"]["L"]
    # the prior scales of (μ₀, μ₁, σ, ξ), in the units of the maxima
    priors = scenario["priors"]
    years = knowledge_base[scenario["sentence"]]["sizes"]["Y"]
    level_of_interval = scenario["expected"]["interval"]
    records = scenario["records"]
    held = 0
    errors = []
    for number in range(records["count"]):
        maxima, covariate = draw_record(
            scenario, variant, years, records["seed"] + number
        )
        # last summer's hottest day, in its climate and in one cooler by the offset
        level = float(maxima[-1])
        now = float(covariate[-1])
        then = now + scenario["counterfactual_offset"]
        parameters = sample(
            maxima, covariate, draws, steps, records["seed"] + number, priors
        )
        ratios = extremes.gev_probability_ratio(parameters, level, now, then)
        tail = (1.0 - level_of_interval) / 2.0
        # quantiles that pick draws, so that an infinite ratio is a value, not a NaN
        low, high = np.quantile(ratios, [tail, 1.0 - tail], method="inverted_cdf")
        truth = true_ratio(scenario, variant, level, now, then)
        held += int(low <= truth <= high)
        estimate = np.quantile(ratios, 0.5, method="inverted_cdf")
        errors.append(float(np.log(estimate) - np.log(truth)))
    coverage = held / records["count"]
    passed = coverage >= scenario["expected"]["coverage_at_least"]
    return Outcome(
        variant["id"],
        variant["expect"],
        coverage,
        records["count"],
        passed,
        tuple(errors),
    )


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Run every variant with the plan selection chose."""
    from geobench.kb.backends.libraries import extremes as library_extremes

    plan = selected_plan(knowledge_base, scenario)
    if plan != ("posterior_sampling", "gev_probability_ratio"):
        raise KeyError(f"the attribution bench has no notation of {plan}")
    return [
        run_variant(
            knowledge_base, scenario, variant, library_extremes.posterior_sampling
        )
        for variant in scenario["variants"]
    ]
