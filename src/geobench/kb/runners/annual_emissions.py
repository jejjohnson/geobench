"""The annual-emissions scenario: a facility that emits during some overpasses and not
others, seen only when the plume test detects it, and the interval a plan gives for its
mean rate over many simulated years.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import statistics
from geobench.kb.runners import detection_curve, plume_detection


@dataclasses.dataclass(frozen=True)
class Year:
    """One year of overpasses of the facility.

    Args:
        detected: d, 1 where the test saw a plume.
        rates: q, the rate of each seen plume, 0 where none was seen   [kg h⁻¹].
        winds: U, the wind of each overpass   [m s⁻¹].
    """

    detected: Float[np.ndarray, " overpass"]
    rates: Float[np.ndarray, " overpass"]
    winds: Float[np.ndarray, " overpass"]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How often a variant's intervals held the facility's true mean rate.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        coverage: Share of the years whose interval held the true mean.
        median_error: Mean over the years of (median − truth) / truth.
        years: Number of simulated years.
        errors: (median − truth) / truth in each year.
        passed: Whether ``coverage`` reaches the scenario's limit.
    """

    variant: str
    expect: str
    coverage: float
    median_error: float
    years: int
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
            f"interval held the truth in {self.coverage:.0%} of {self.years} years, "
            f"median off by {self.median_error:+.0%}"
        )

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "coverage": self.coverage,
            "median_error": self.median_error,
            "years": float(self.years),
        }


def true_mean_rate(facility: Entry) -> float:
    """E[Q] = π exp(μ + σ² / 2), the facility's mean rate over its overpasses.

    Examples:
        >>> true_mean_rate({"on_share": 0.5, "rate_median_kg_per_h": 10.0,
        ...                 "rate_log_sd": 0.0})
        5.0
    """
    # μ = log(median of q)
    location = np.log(facility["rate_median_kg_per_h"])
    spread = facility["rate_log_sd"]
    return float(facility["on_share"] * np.exp(location + spread**2 / 2.0))


def given_curve(knowledge_base: KnowledgeBase, scenario: Entry) -> np.ndarray:
    """The detection curve the sentence is given: the logistic fit to the referee's
    scenes at the reference rates over wind, as estimate_detection_probability fits it.
    """
    reference = scenario["reference"]
    shares = detection_curve.reference_curve(knowledge_base, scenario)
    scenes = reference["scenes"]
    # every reference scene as one outcome at its rate over wind
    predictor = np.repeat(np.array(reference["rate_over_wind"], dtype=float), scenes)
    hits = np.round(shares * scenes).astype(int)
    outcome = np.concatenate([np.arange(scenes) < count for count in hits]).astype(
        float
    )
    binding = knowledge_base["fit_detection_curve"]["bindings"]["logistic_regression"]
    return statistics.logistic_regression(outcome, predictor, binding["sizes"]["I"])


def facility_year(knowledge_base: KnowledgeBase, scenario: Entry, seed: int) -> Year:
    """One year of overpasses: on in a share π of them at a lognormal rate.

    Each scene is simulated and tested; overpass k uses the scene seed ``seed + k``.
    """
    facility = scenario["facility"]
    count = knowledge_base[scenario["sentence"]]["sizes"]["O"]
    rng = np.random.default_rng(seed)
    on = rng.random(count) < facility["on_share"]
    # log q ~ 𝒩(log median, σ²)
    log_rates = rng.normal(
        np.log(facility["rate_median_kg_per_h"]), facility["rate_log_sd"], count
    )
    rates = np.exp(log_rates)
    low_wind, high_wind = facility["wind_m_per_s"]
    winds = rng.uniform(low_wind, high_wind, count)
    test = detection_curve.detector(knowledge_base, scenario)
    detected = np.zeros(count)
    for index in np.flatnonzero(on):
        truth = {**scenario["truth"], "wind_speed_m_per_s": float(winds[index])}
        world = {**scenario, "truth": truth}
        source = {"source_rate_kg_per_h": float(rates[index])}
        field = plume_detection.retrieved_field(world, source, seed + int(index))
        detected[index] = float(plume_detection.decide(knowledge_base, test, field))
    seen_rates = np.where(detected > 0, rates, 0.0)
    return Year(detected, seen_rates, winds)


def selected_estimate(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The strategy of the best feasible plan for the sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies[-1]


def _shifted(curve: np.ndarray, factor: float) -> np.ndarray:
    # P_d(c r) = σ(β₀ + β₁ log c + β₁ log r): the curve as if every plume were c times
    # stronger
    return np.array([curve[0] + curve[1] * np.log(factor), curve[1]])


def run_variant(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    variant: Entry,
    curve: np.ndarray,
    estimate: Callable[..., np.ndarray],
) -> Outcome:
    """Estimate every simulated year of a variant and count the intervals that hold the
    truth.

    The number of draws comes from the clause's binding of the strategy.
    """
    binding = knowledge_base["estimate_mean_emission_rate"]["bindings"][
        "thinned_marked_point_process"
    ]
    draws = binding["sizes"]["K"]
    sampler = scenario["sampler"]
    level = scenario["expected"]["interval"]
    truth = true_mean_rate(scenario["facility"])
    curve = _shifted(curve, variant.get("curve_shift", 1.0))
    years = scenario["years"]
    held = 0
    errors = []
    count = knowledge_base[scenario["sentence"]]["sizes"]["O"]
    for number in range(years["count"]):
        # year y's scenes take the seeds after year y − 1's
        year = facility_year(knowledge_base, scenario, years["seed"] + number * count)
        totals = estimate(
            year.detected,
            year.rates,
            year.winds,
            curve,
            draws,
            sampler["warmup"],
            sampler["seed"] + number,
        )
        low, high = np.quantile(totals, [(1 - level) / 2, (1 + level) / 2])
        held += int(low <= truth <= high)
        # (median − truth) / truth
        errors.append((np.median(totals) - truth) / truth)
    coverage = held / years["count"]
    passed = coverage >= scenario["expected"]["coverage_at_least"]
    return Outcome(
        variant["id"],
        variant["expect"],
        coverage,
        float(np.mean(errors)),
        years["count"],
        passed,
        tuple(float(error) for error in errors),
    )


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Run every variant with the strategy selection chose."""
    from geobench.kb.backends.libraries import emissions

    strategy = selected_estimate(knowledge_base, scenario)
    if strategy != "thinned_marked_point_process":
        raise KeyError(f"the annual-emissions bench has no notation of {strategy}")
    curve = given_curve(knowledge_base, scenario)
    estimate = emissions.thinned_marked_point_process
    return [
        run_variant(knowledge_base, scenario, variant, curve, estimate)
        for variant in scenario["variants"]
    ]
