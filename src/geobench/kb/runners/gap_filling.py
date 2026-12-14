"""The cloud-gap scenario: a month of daily sea surface temperature maps of a field of a
few modes, clouds of random shapes over them, and how well a plan's estimate of its
own error where clouds were matches the error it made there.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.kb.backends.numpy import gaps
from geobench.worlds.referees.fourier_field import matern_fourier_values


@dataclasses.dataclass(frozen=True)
class Month:
    """A month of maps: the truth, what was observed, and where.

    Args:
        truth: x, the temperature anomaly a clear sky would have shown   [K].
        observed: Where the sky was clear.
    """

    truth: Float[np.ndarray, "time cell"]
    observed: Bool[np.ndarray, "time cell"]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How a variant's estimated gap error compared with the error made.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        true_error: √(mean (x̂ − x)²) over the cells under cloud   [K].
        estimated_error: ε, the plan's estimate of it   [K].
        passed: Whether ε / true error lies within the scenario's limits.
    """

    variant: str
    expect: str
    true_error: float
    estimated_error: float
    passed: bool

    @property
    def ratio(self) -> float:
        """ε over the true error: 1 when the estimate is right."""
        return self.estimated_error / self.true_error

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        return (
            f"error under clouds {self.true_error:.3f} K, estimated "
            f"{self.estimated_error:.3f} K (ratio {self.ratio:.2f})"
        )

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "true_error": self.true_error,
            "estimated_error": self.estimated_error,
            "ratio": self.ratio,
        }


def _points(grid: Entry) -> np.ndarray:
    north = (np.arange(grid["rows"]) + 0.5) * grid["spacing_m"]
    east = (np.arange(grid["columns"]) + 0.5) * grid["spacing_m"]
    north_grid, east_grid = np.meshgrid(north, east, indexing="ij")
    return np.column_stack([east_grid.ravel(), north_grid.ravel()])


def draw_month(knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry) -> Month:
    """One month: a field of a few modes with AR(1) amplitudes, white sensor noise, and
    clouds where a smooth random field is high, leaning over cold water by the
    variant's correlation.
    """
    truth_settings = {**scenario["truth"], **variant.get("truth", {})}
    clouds = {**scenario["clouds"], **variant.get("clouds", {})}
    days = knowledge_base[scenario["sentence"]]["sizes"]["T"]
    rng = np.random.default_rng(scenario["seed"])
    points = _points(scenario["grid"])
    # --- referee: x_t = Σ_m a_m(t) φ_m + ε ---
    field = np.zeros((days, points.shape[0]))
    for mode in range(truth_settings["modes"]):
        pattern = matern_fourier_values(
            points,
            truth_settings["length_scale_m"],
            1.0,
            truth_settings["smoothness"],
            truth_settings["features"],
            rng,
        )
        # σ_m = σ₁ dᵐ
        scale = truth_settings["first_mode_sd_K"] * truth_settings["mode_decay"] ** mode
        persistence = truth_settings["day_to_day_correlation"]
        amplitude = np.zeros(days)
        amplitude[0] = scale * rng.standard_normal()
        for day in range(1, days):
            # a(t) = ρ a(t − 1) + σ √(1 − ρ²) w(t)
            shock = scale * np.sqrt(1.0 - persistence**2) * rng.standard_normal()
            amplitude[day] = persistence * amplitude[day - 1] + shock
        field += np.outer(amplitude, pattern)
    noise = truth_settings["sensor_noise_K"] * rng.standard_normal(field.shape)
    truth = field + noise
    # --- clouds: high values of a smooth field, leaning over cold water ---
    lean = clouds["over_cold_water"]
    observed = np.zeros(field.shape, dtype=bool)
    for day in range(days):
        cover = matern_fourier_values(
            points,
            clouds["length_scale_m"],
            1.0,
            clouds["smoothness"],
            clouds["features"],
            rng,
        )
        cold = -(field[day] - field[day].mean()) / field[day].std()
        # c = λ · (cold) + √(1 − λ²) · c₀, standardised
        lean_field = lean * cold + np.sqrt(1.0 - lean**2) * cover / cover.std()
        threshold = np.quantile(lean_field, 1.0 - clouds["cover"])
        observed[day] = lean_field <= threshold
    return Month(truth, observed)


def selected_plan(knowledge_base: KnowledgeBase, scenario: Entry) -> tuple[str, ...]:
    """The best feasible plan for the sentence, one strategy per clause.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies


def _refill(knowledge_base: KnowledgeBase) -> gaps.Refill:
    # the reconstruction with its binding's modes and passes, its tolerance declared
    binding = knowledge_base["reconstruct_under_clouds"]["bindings"][
        "eof_reconstruction"
    ]
    tolerance = knowledge_base["eof_reconstruction"]["settings"]["tolerance"]
    return functools.partial(
        gaps.eof_reconstruction,
        modes=binding["sizes"]["r"],
        iterations=binding["sizes"]["I"],
        tolerance=tolerance,
    )


def estimated_error(
    knowledge_base: KnowledgeBase, strategy: str, month: Month, seed: int
) -> float:
    """A strategy's estimate of the fill's error under clouds.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    binding = knowledge_base["estimate_gap_error"]["bindings"][strategy]
    repeats = binding["sizes"]["R"]
    refill = _refill(knowledge_base)
    share = knowledge_base[strategy]["settings"]["held_out_share"]
    rng = np.random.default_rng(seed)
    if strategy == "cloud_shaped_holdout":
        return gaps.cloud_shaped_holdout(
            month.truth, month.observed, refill, share, repeats, rng
        )
    if strategy == "random_holdout":
        return gaps.random_holdout(
            month.truth, month.observed, refill, share, repeats, rng
        )
    raise KeyError(f"the gap bench has no notation of {strategy}")


def true_error(knowledge_base: KnowledgeBase, month: Month) -> float:
    """√(mean (x̂ − x)²) over the cells under cloud, for the fill from the clear ones."""
    filled = _refill(knowledge_base)(month.truth, month.observed)
    residual = filled[~month.observed] - month.truth[~month.observed]
    return float(np.sqrt(np.mean(residual**2)))


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Fill every variant's month and compare the estimated error with the true one."""
    fill, estimate = selected_plan(knowledge_base, scenario)
    if fill != "eof_reconstruction":
        raise KeyError(f"the gap bench has no notation of {fill}")
    low, high = scenario["expected"]["ratio_between"]
    outcomes = []
    for variant in scenario["variants"]:
        month = draw_month(knowledge_base, scenario, variant)
        made = true_error(knowledge_base, month)
        said = estimated_error(knowledge_base, estimate, month, scenario["seed"])
        passed = low <= said / made <= high
        outcomes.append(Outcome(variant["id"], variant["expect"], made, said, passed))
    return outcomes


def measure_estimates(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> dict[str, dict[str, float]]:
    """Each measured strategy's estimate over the true error on each measured variant.

    This is what the knowledge base reads, through an ``exercised_in`` pointer.
    """
    measure = scenario["measure"]
    variants = {variant["id"]: variant for variant in scenario["variants"]}
    found: dict[str, dict[str, float]] = {name: {} for name in measure["strategies"]}
    for name in measure["variants"]:
        month = draw_month(knowledge_base, scenario, variants[name])
        made = true_error(knowledge_base, month)
        for strategy in measure["strategies"]:
            said = estimated_error(knowledge_base, strategy, month, scenario["seed"])
            found[strategy][name] = said / made
    return found
