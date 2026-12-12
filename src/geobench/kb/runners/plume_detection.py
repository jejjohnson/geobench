"""The detection scenario: many scenes with a known source rate, and the rate at which
a test says yes.
"""

from __future__ import annotations

import dataclasses

import einx
import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy.detection import (
    connected_excess_test,
    peak_exceedance_test,
)
from geobench.kb.backends.numpy.methane import matched_filter
from geobench.worlds.observers.spectrometer import simulate_scene
from geobench.worlds.referees.gaussian_plume import (
    gaussian_plume_column,
    ppm_m_to_kg_per_m2,
)


KG_PER_H = 1.0 / 3600.0


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of running one test on every scene of one variant.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        source_rate: Source rate of the referee, Q   [kg h⁻¹]; zero for empty scenes.
        yes_rate: Share of the scenes the test said "yes" to.
        scenes: Number of scenes.
        passed: Whether ``yes_rate`` is on the right side of the scenario's limit.
    """

    variant: str
    expect: str
    source_rate: float
    yes_rate: float
    scenes: int
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        kind = "false alarms" if self.source_rate == 0.0 else "detections"
        count = round(self.yes_rate * self.scenes)
        return f"{kind} in {count} of {self.scenes} scenes ({self.yes_rate:.1%})"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "source_rate_kg_per_h": self.source_rate,
            "yes_rate": self.yes_rate,
            "scenes": float(self.scenes),
        }


def retrieved_field(
    scenario: Entry, variant: Entry, seed: int
) -> Float[np.ndarray, "along cross"]:
    """One scene of a variant, through the referee, the generator and the retrieval.

    Returns:
        The matched-filter column α̂   [ppm m].
    """
    truth, observations = scenario["truth"], scenario["observations"]
    grid = {**scenario["grid"], **variant.get("grid", {})}
    cell_size = grid["cell_size_m"]
    rng = np.random.default_rng(seed)

    # --- referee ---
    along_index = np.arange(grid["along"]) - grid["source_along"]
    downwind_distance = (along_index + 0.5) * cell_size
    crosswind_offset = (np.arange(grid["cross"]) - grid["cross"] // 2) * cell_size
    true_column_mass = gaussian_plume_column(
        variant["source_rate_kg_per_h"] * KG_PER_H,
        truth["wind_speed_m_per_s"],
        downwind_distance,
        crosswind_offset,
        cell_size,
    )

    # --- generator ---
    factor = ppm_m_to_kg_per_m2(truth["air_temperature_K"], truth["air_pressure_Pa"])
    true_column = true_column_mass / factor
    flat_column = einx.id("along cross -> (along cross)", true_column)
    radiance, target = simulate_scene(
        flat_column,
        observations["channels"],
        observations["retrieval_noise_ppm_m"],
        observations["brightness_variation"],
        rng,
    )

    # --- parse: retrieve ---
    valid = np.ones(flat_column.shape[0], dtype=bool)
    flat_amount, _ = matched_filter(radiance, target, valid)
    return einx.id("(along cross) -> along cross", flat_amount, along=grid["along"])


def _decide(strategy: str, settings: Entry, sizes: Entry, field: np.ndarray) -> bool:
    rate = settings["false_alarm_rate"]
    if strategy == "peak_exceedance_test":
        return peak_exceedance_test(field, rate)
    if strategy == "connected_excess_test":
        return connected_excess_test(field, rate, settings["k"], sizes["S"])
    raise KeyError(f"the detection bench has no notation of {strategy}")


def decide(knowledge_base: KnowledgeBase, strategy: str, field: np.ndarray) -> bool:
    """Whether a test says "yes" to a retrieved field, with the settings the detection
    clause binds for it.

    Raises:
        KeyError: If the bench has no notation of the test.
    """
    binding = knowledge_base["detect_plume"]["bindings"][strategy]
    return _decide(strategy, binding["settings"], binding.get("sizes", {}), field)


def run_variant(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, strategy: str
) -> Outcome:
    """Run one test on every scene of a variant and compare its rate with the limit.

    The false-alarm rate and the other settings come from the clause's binding of
    the strategy, so the bench runs what the entries declare.
    """
    scenes = variant.get("scenes", scenario["observations"]["scenes"])
    decisions = [
        decide(knowledge_base, strategy, retrieved_field(scenario, variant, seed))
        for seed in range(scenes)
    ]
    yes_rate = float(np.mean(decisions))
    expected = scenario["expected"]
    source_rate = variant["source_rate_kg_per_h"]
    if source_rate == 0.0:
        passed = yes_rate <= expected["false_alarm_rate_at_most"]
    else:
        passed = yes_rate >= expected["detection_rate_at_least"]
    return Outcome(
        variant["id"], variant["expect"], source_rate, yes_rate, scenes, passed
    )


def selected_test(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """Detection strategy of the best feasible plan for the scenario's sentence.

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
    """Run every variant of the scenario with the test selection chose."""
    strategy = selected_test(knowledge_base, scenario)
    return [
        run_variant(knowledge_base, scenario, variant, strategy)
        for variant in scenario["variants"]
    ]


def detection_curve(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    strategy: str,
    source_rates: list[float],
    scenes: int = 100,
) -> list[float]:
    """Detection rate of one test at each source rate   [kg h⁻¹].

    This is what the knowledge base reads, through an ``exercised_in`` pointer,
    for a detection strategy: the accuracy no entry could declare.
    """
    rates = []
    for source_rate in source_rates:
        variant = {
            "id": f"curve_{source_rate:g}",
            "source_rate_kg_per_h": source_rate,
            "expect": "pass",
            "scenes": scenes,
        }
        outcome = run_variant(knowledge_base, scenario, variant, strategy)
        rates.append(outcome.yes_rate)
    return rates
