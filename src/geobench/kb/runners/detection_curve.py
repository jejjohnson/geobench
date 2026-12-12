"""The detection-curve scenario: overpasses of sources of known rate in a known wind,
each detected or not by the bench's plume test, and the curve a plan fits to them
against the curve the referee gives.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import statistics
from geobench.kb.runners import plume_detection


@dataclasses.dataclass(frozen=True)
class Overpasses:
    """A year of overpasses: each source's rate, the wind, and the test's decision.

    Args:
        rates: Q, the source rates   [kg h⁻¹].
        winds: U, the wind speeds   [m s⁻¹].
        detected: d, 1 where the test said "yes".
    """

    rates: Float[np.ndarray, " overpass"]
    winds: Float[np.ndarray, " overpass"]
    detected: Float[np.ndarray, " overpass"]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """The curve one variant's plan fitted, scored against the referee's.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        curve_error: max_j |P̂(r_j) − P(r_j)| over the reference points, the largest
            gap between the fitted curve and the referee's; 1, the largest a gap
            between two probabilities can be, where the fitted curve says nothing.
        overpasses: Number of overpasses.
        passed: Whether ``curve_error`` is within the scenario's limit.
    """

    variant: str
    expect: str
    curve_error: float
    overpasses: int
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        error = f"{self.curve_error:.2f}"
        return f"curve off by at most {error} ({self.overpasses} overpasses)"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {"curve_error": self.curve_error, "overpasses": float(self.overpasses)}


def _scene_scenario(scenario: Entry, wind: float) -> Entry:
    # the detection scenario's world, in this overpass's wind
    truth = {**scenario["truth"], "wind_speed_m_per_s": wind}
    return {**scenario, "truth": truth}


def detector(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The test the detection sentence's chosen plan runs on each scene."""
    detection = {"sentence": scenario["detector_sentence"]}
    return plume_detection.selected_test(knowledge_base, detection)


def overpass_year(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, seed: int
) -> Overpasses:
    """One year of overpasses: rates log-uniform and winds uniform in the variant's
    ranges, each scene simulated and tested.

    Scene k of the year uses the seed ``seed + k``.
    """
    settings = {**scenario["overpasses"], **variant.get("overpasses", {})}
    count = knowledge_base[scenario["sentence"]]["sizes"]["O"]
    rng = np.random.default_rng(seed)
    low, high = np.log(settings["rate_kg_per_h"])
    # log Q ~ U(log Q_min, log Q_max)
    log_rates = rng.uniform(low, high, count)
    rates = np.exp(log_rates)
    low_wind, high_wind = settings["wind_m_per_s"]
    winds = rng.uniform(low_wind, high_wind, count)
    test = detector(knowledge_base, scenario)
    detected = np.zeros(count)
    for index in range(count):
        world = _scene_scenario(scenario, float(winds[index]))
        source = {"source_rate_kg_per_h": float(rates[index])}
        field = plume_detection.retrieved_field(world, source, seed + index)
        detected[index] = float(plume_detection.decide(knowledge_base, test, field))
    return Overpasses(rates, winds, detected)


def reference_curve(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> Float[np.ndarray, " point"]:
    """The referee's curve: the share of scenes the test detects at each reference
    rate over wind, in the reference wind.
    """
    reference = scenario["reference"]
    wind = reference["wind_m_per_s"]
    world = _scene_scenario(scenario, wind)
    test = detector(knowledge_base, scenario)
    shares = []
    for ratio in reference["rate_over_wind"]:
        # Q = r U
        source = {"source_rate_kg_per_h": ratio * wind}
        decisions = [
            plume_detection.decide(
                knowledge_base,
                test,
                plume_detection.retrieved_field(world, source, reference["seed"] + k),
            )
            for k in range(reference["scenes"])
        ]
        shares.append(float(np.mean(decisions)))
    return np.array(shares)


def fitted_curve(
    knowledge_base: KnowledgeBase,
    strategy: str,
    overpasses: Overpasses,
    points: Float[np.ndarray, " point"],
) -> Float[np.ndarray, " point"]:
    """The curve a strategy fits to a year of overpasses, read at the points.

    Its settings come from the strategy and from the clause's binding of it, so the
    bench runs what the entries declare.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    # r = Q / U
    ratio = statistics.elementwise_ratio(overpasses.rates, overpasses.winds)
    binding = knowledge_base["fit_detection_curve"]["bindings"][strategy]
    if strategy == "logistic_regression":
        iterations = binding["sizes"]["I"]
        try:
            weights = statistics.logistic_regression(
                overpasses.detected, ratio, iterations
            )
        except np.linalg.LinAlgError:
            # outcomes that separate perfectly: no finite fit, so no curve
            return np.full(points.shape, np.nan)
        return statistics.logistic_curve(weights, points)
    if strategy == "binned_detection_fraction":
        bins = knowledge_base[strategy]["settings"]["bins"]
        return statistics.binned_curve(ratio, overpasses.detected, bins, points)
    raise KeyError(f"the detection-curve bench has no notation of {strategy}")


def curve_error(
    fitted: Float[np.ndarray, " point"], reference: Float[np.ndarray, " point"]
) -> float:
    """max_j |P̂(r_j) − P(r_j)|, and 1 where the fitted curve says nothing.

    Examples:
        >>> curve_error(np.array([0.1, 0.9]), np.array([0.0, 1.0]))
        0.1
        >>> curve_error(np.array([np.nan, 0.5]), np.array([0.0, 0.5]))
        1.0
    """
    gaps = np.abs(fitted - reference)
    if np.isnan(gaps).any():
        # no curve at a point: as far off as two probabilities can be
        return 1.0
    return float(np.round(np.max(gaps), 12))


def selected_fit(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The curve-fitting strategy of the best feasible plan for the sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies[-1]


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Fit every variant's year of overpasses with the plan selection chose."""
    strategy = selected_fit(knowledge_base, scenario)
    reference = reference_curve(knowledge_base, scenario)
    points = np.array(scenario["reference"]["rate_over_wind"], dtype=float)
    limit = scenario["expected"]["curve_error_at_most"]
    outcomes = []
    for variant in scenario["variants"]:
        year = overpass_year(knowledge_base, scenario, variant, scenario["seed"])
        fitted = fitted_curve(knowledge_base, strategy, year, points)
        error = curve_error(fitted, reference)
        outcome = Outcome(
            variant["id"], variant["expect"], error, year.rates.size, error <= limit
        )
        outcomes.append(outcome)
    return outcomes


def measure_curves(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> dict[str, list[float]]:
    """The curve error of each measured strategy over several years of overpasses.

    This is what the knowledge base reads, through an ``exercised_in`` pointer: how
    far a curve fitted to one year sits from the referee's.
    """
    measure = scenario["measure"]
    reference = reference_curve(knowledge_base, scenario)
    points = np.array(scenario["reference"]["rate_over_wind"], dtype=float)
    baseline = scenario["variants"][0]
    errors: dict[str, list[float]] = {name: [] for name in measure["strategies"]}
    count = knowledge_base[scenario["sentence"]]["sizes"]["O"]
    for year in range(measure["years"]):
        # year y's scenes take the seeds after year y − 1's
        seed = measure["seed"] + year * count
        overpasses = overpass_year(knowledge_base, scenario, baseline, seed)
        for name in measure["strategies"]:
            fitted = fitted_curve(knowledge_base, name, overpasses, points)
            errors[name].append(curve_error(fitted, reference))
    return errors
