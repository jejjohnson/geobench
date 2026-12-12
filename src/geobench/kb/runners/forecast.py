"""The forecast scenario: sea level maps of a linear system whose modes propagate and
decay, a year of hindcasts at the sentence's lead, and whether the plan's verdict on
beating persistence is the verdict a long record gives.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import forecast
from geobench.worlds.referees.fourier_field import matern_fourier_values
from geobench.worlds.referees.linear_system import rotation_matrix, run_system


@dataclasses.dataclass(frozen=True)
class Outcome:
    """The skill a variant's year of hindcasts gave, against a long record's.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        skill: SS over the year of hindcasts.
        long_run_skill: SS of the same model over the long record.
        passed: Whether the year's verdict (SS > 0) is the long record's, and the two
            skills are within the scenario's tolerance.
    """

    variant: str
    expect: str
    skill: float
    long_run_skill: float
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        long_run = f"{self.long_run_skill:+.2f}"
        return f"skill {self.skill:+.2f} over the year, {long_run} long run"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {"skill": self.skill, "long_run_skill": self.long_run_skill}


def _maps(
    world: Entry,
    patterns: Float[np.ndarray, "mode cell"],
    states: Float[np.ndarray, "time mode"],
    rng: np.random.Generator,
) -> Float[np.ndarray, "time cell"]:
    # x_t = Σ_m z_m(t) φ_m σ + ε_t
    maps = world["mode_sd_m"] * states @ patterns
    return maps + world["map_error_m"] * rng.standard_normal(maps.shape)


def run_variant(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, strategy: str
) -> Outcome:
    """Fit on the training record, hindcast the year, and verify on the long record."""
    if strategy != "linear_inverse_model":
        raise KeyError(f"the forecast bench has no notation of {strategy}")
    world = {**scenario["world"], **variant.get("world", {})}
    record = {**scenario["record"], **variant.get("record", {})}
    settings = knowledge_base[strategy]["settings"]
    lead = settings["lead_days"]
    hindcasts = knowledge_base[scenario["sentence"]]["sizes"]["H"]
    rng = np.random.default_rng(scenario["seed"])
    grid = scenario["grid"]
    north = (np.arange(grid["rows"]) + 0.5) * grid["spacing_m"]
    east = (np.arange(grid["columns"]) + 0.5) * grid["spacing_m"]
    north_grid, east_grid = np.meshgrid(north, east, indexing="ij")
    points = np.column_stack([east_grid.ravel(), north_grid.ravel()])
    matrix = rotation_matrix(np.array(world["periods_days"], float), world["damping"])
    patterns = np.stack(
        [
            matern_fourier_values(
                points,
                world["length_scale_m"],
                1.0 / points.shape[0],
                world["smoothness"],
                world["features"],
                rng,
            )
            for _ in range(matrix.shape[0])
        ]
    )
    # --- the record the model is fitted on, then the year it hindcasts ---
    days = record["training_days"] + hindcasts + lead
    maps = _maps(world, patterns, run_system(matrix, days, rng), rng)
    training = maps[: record["training_days"]]
    model = forecast.linear_inverse_model(
        training, settings["modes"], settings["fit_lag_days"]
    )
    starts = maps[record["training_days"] : record["training_days"] + hindcasts]
    verifying = maps[record["training_days"] + lead :]
    predicted = forecast.forecast(model, starts, lead)
    skill = forecast.mse_skill_score(predicted, starts, verifying)
    # --- the same model over a long record of the same world ---
    long_maps = _maps(
        world, patterns, run_system(matrix, record["long_days"], rng), rng
    )
    long_starts = long_maps[:-lead]
    long_predicted = forecast.forecast(model, long_starts, lead)
    long_run = forecast.mse_skill_score(long_predicted, long_starts, long_maps[lead:])
    agree = (skill > 0.0) == (long_run > 0.0)
    close = abs(skill - long_run) <= scenario["expected"]["skill_within"]
    return Outcome(variant["id"], variant["expect"], skill, long_run, agree and close)


def selected_model(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The forecasting strategy of the best feasible plan for the sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies[0]


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Run every variant with the forecasting strategy selection chose."""
    strategy = selected_model(knowledge_base, scenario)
    return [
        run_variant(knowledge_base, scenario, variant, strategy)
        for variant in scenario["variants"]
    ]
