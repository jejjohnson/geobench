"""The methane flux scenario: run the selected plan on a simulated scene and score its
flux against the referee.
"""

from __future__ import annotations

import dataclasses

import einx
import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase

from geobench.data.observers.spectrometer import simulate_scene
from geobench.data.referees.gaussian_plume import (
    gaussian_plume_column,
    ppm_m_to_kg_per_m2,
)
from geobench.experiment.backends.numpy.methane import NUMPY_STEPS
from geobench.experiment.backends.steps import Steps


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of running the accepted parse on one variant of a scenario.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        true_flux: Source rate of the referee, Q   [kg s⁻¹].
        estimated_flux: Flux the parse returned, Q̂   [kg s⁻¹].
        relative_error: (Q̂ − Q) / Q.
        relative_uncertainty: Relative one-sigma the parse reports for Q̂.
        passed: Whether |relative_error| is within the scenario's tolerance.
    """

    variant: str
    expect: str
    true_flux: float
    estimated_flux: float
    relative_error: float
    relative_uncertainty: float
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        error = f"error {self.relative_error:+.1%}"
        return f"{error}, reported ±{self.relative_uncertainty:.1%}"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "relative_error": self.relative_error,
            "relative_uncertainty": self.relative_uncertainty,
            "true_flux_kg_per_s": self.true_flux,
            "estimated_flux_kg_per_s": self.estimated_flux,
        }


def run_variant(
    scenario: Entry,
    variant: Entry,
    wind_uncertainty: float,
    method_error: float,
    *,
    factor: float,
    flux_strategy: str = "ime_flux",
    steps: Steps = NUMPY_STEPS,
    seed: int | None = None,
) -> Outcome:
    """Run the accepted parse on one variant and compare with the referee's truth.

    Algorithm:
        1. Referee: Gaussian-plume column for the true source rate and wind, turned
           into ppm m with the air temperature and pressure of the truth.
        2. Generator: radiance from the column, with noise and surface brightness.
        3. Hide the cells the variant covers, and perturb the wind estimate.
        4. Parse: matched filter, unit conversion with the clause's factor,
           threshold mask, then the flux strategy.
        5. Compare Q̂ with Q against the scenario's tolerance.

    The referee and the parse convert units separately. When the air of the truth
    is not the air the clause's factor assumes, the flux is off by their ratio.

    Args:
        scenario: The scenario entry.
        variant: One of its variants.
        wind_uncertainty: ε_U, relative uncertainty the sentence declares for the wind.
        method_error: ε_method, relative error the flux strategy declares for itself.
        factor: c the parse converts with   [kg m⁻² per ppm m].
        flux_strategy: ``ime_flux`` or ``cross_sectional_flux``.
        steps: The backend that runs the steps after the retrieval.
        seed: Seed of the scene's noise; the scenario's own when ``None``.

    Returns:
        The outcome, with the relative one-sigma √(ε_U² + ε_noise² + ε_method²).
    """
    truth, grid, observations = (
        scenario["truth"],
        scenario["grid"],
        scenario["observations"],
    )
    cell_size = grid["cell_size_m"]
    source_rate = truth["source_rate_kg_per_s"]
    rng = np.random.default_rng(observations["seed"] if seed is None else seed)

    # --- referee ---
    along_index = np.arange(grid["along"]) - grid["source_along"]
    downwind_distance = (along_index + 0.5) * cell_size
    crosswind_offset = (np.arange(grid["cross"]) - grid["cross"] // 2) * cell_size
    true_column_mass = gaussian_plume_column(
        source_rate,
        truth["wind_speed_m_per_s"],
        downwind_distance,
        crosswind_offset,
        cell_size,
    )

    # --- generator ---
    air_temperature = variant.get("air_temperature_K", truth["air_temperature_K"])
    true_factor = ppm_m_to_kg_per_m2(air_temperature, truth["air_pressure_Pa"])
    true_column = true_column_mass / true_factor
    flat_column = einx.id("along cross -> (along cross)", true_column)
    radiance, target = simulate_scene(
        flat_column,
        observations["channels"],
        observations["retrieval_noise_ppm_m"],
        observations["brightness_variation"],
        rng,
    )

    # --- variant ---
    valid = np.ones((grid["along"], grid["cross"]), dtype=bool)
    hidden = variant.get("hidden")
    if hidden == "downwind_half":
        valid[grid["along"] // 2 :, :] = False
    if hidden == "one_side":
        valid[:, grid["cross"] // 2 :] = False
    wind_estimate = truth["wind_speed_m_per_s"] * (1.0 + variant.get("wind_error", 0.0))

    # --- parse: retrieve, convert, mask, quantify ---
    flat_valid = einx.id("along cross -> (along cross)", valid)
    flat_amount, amount_noise = steps.retrieve(radiance, target, flat_valid)
    flat_amount = np.asarray(flat_amount)
    column = einx.id("(along cross) -> along cross", flat_amount, along=grid["along"])
    column_mass = np.asarray(steps.convert(column, factor))
    mask = np.asarray(steps.mask(column_mass, valid))
    # σ_Ω = c σ_α   [kg m⁻²]
    cell_noise = factor * amount_noise
    flux, relative_noise = steps.quantify[flux_strategy](
        column_mass, mask, wind_estimate, cell_size, cell_noise
    )

    # --- compare ---
    # ε_Q = √(ε_U² + ε_noise² + ε_method²)
    variance = wind_uncertainty**2 + relative_noise**2 + method_error**2
    relative_uncertainty = float(np.sqrt(variance))
    relative_error = (flux - source_rate) / source_rate
    passed = abs(relative_error) <= scenario["expected"]["relative_tolerance"]
    return Outcome(
        variant["id"],
        variant["expect"],
        source_rate,
        flux,
        relative_error,
        relative_uncertainty,
        passed,
    )


def clause_factor(knowledge_base: KnowledgeBase) -> float:
    """c the unit-conversion clause of the parse is bound with."""
    bindings = knowledge_base["convert_column_units"]["bindings"]
    return float(bindings["scale_by_constant"]["settings"]["factor"])


def selected_flux_strategy(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """Flux strategy of the best feasible plan for the scenario's sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies[-1]


def _declared(knowledge_base: KnowledgeBase, scenario: Entry, strategy: str):
    sentence = knowledge_base[scenario["sentence"]]
    wind_uncertainty = sentence["given"]["wind_estimate"]["relative_uncertainty"]
    method_error = float(knowledge_base[strategy]["costs"]["accuracy"]["expr"])
    return wind_uncertainty, method_error


def run_scenario(
    knowledge_base: KnowledgeBase, scenario: Entry, steps: Steps = NUMPY_STEPS
) -> list[Outcome]:
    """Run every variant of the scenario with the plan selection chose.

    The wind's uncertainty comes from the sentence, the flux strategy's own error
    from its entry and the conversion factor from the clause's binding, so the
    bench runs what the entries declare.
    """
    strategy = selected_flux_strategy(knowledge_base, scenario)
    wind_uncertainty, method_error = _declared(knowledge_base, scenario, strategy)
    return [
        run_variant(
            scenario,
            variant,
            wind_uncertainty,
            method_error,
            factor=clause_factor(knowledge_base),
            flux_strategy=strategy,
            steps=steps,
        )
        for variant in scenario["variants"]
    ]


def measure_baseline(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    strategy: str,
    seeds: int = 8,
    steps: Steps = NUMPY_STEPS,
) -> list[float]:
    """Relative error of one flux strategy on the baseline, over several noise seeds.

    This is what the knowledge base reads, through an ``exercised_in`` pointer, for
    the strategy: a caveat beside its plan, never its declared cost.
    """
    baseline = next(v for v in scenario["variants"] if v["id"] == "baseline")
    wind_uncertainty, method_error = _declared(knowledge_base, scenario, strategy)
    outcomes = [
        run_variant(
            scenario,
            baseline,
            wind_uncertainty,
            method_error,
            factor=clause_factor(knowledge_base),
            flux_strategy=strategy,
            steps=steps,
            seed=seed,
        )
        for seed in range(seeds)
    ]
    return [outcome.relative_error for outcome in outcomes]
