"""The mapping scenarios: a random field of known covariance, scattered measurements of
it, and the selected map scored against the field.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import einx
import numpy as np
from geokb._src.entries import Entry, KnowledgeBase

from geobench.data.observers.soundings import make_soundings
from geobench.data.observers.tracks import make_tracks
from geobench.data.referees.random_field import matern32_covariance
from geobench.experiment.backends.numpy.mapping import local_optimal_interpolation


Interpolator = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float, float, float, int],
    tuple[np.ndarray, np.ndarray],
]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of running the ``interpolate`` parse on one variant of a scenario.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        skill: 1 − mean((x̂ − x)²) / σ², the share of the field's variance explained.
        calibration: mean(z²) with z = (x̂ − x) / √v; 1 when the stated errors are
            right, above 1 when they are too small.
        passed: Whether skill and calibration are both within the scenario's limits.
    """

    variant: str
    expect: str
    skill: float
    calibration: float
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        return f"skill {self.skill:.2f}, calibration {self.calibration:.2f}"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {"skill": self.skill, "calibration": self.calibration}


def run_variant(
    scenario: Entry,
    variant: Entry,
    interpolate: Interpolator = local_optimal_interpolation,
) -> Outcome:
    """Run one variant over several random draws and average the two scores.

    One draw cannot test calibration: the errors of neighbouring cells move
    together, so mean(z²) of a single map scatters widely around 1 even when the
    stated variances are exactly right. The scenario therefore asks for several
    draws, and the limits apply to the averages.

    Args:
        scenario: The scenario entry.
        variant: One of its variants.
        interpolate: The mapping step: observation values and positions, cell
            positions, ℓ, σ², σ_ε² and the number of neighbours to the mean and
            variance per cell. Another backend can replace it
            (``geobench.experiment.backends.geostack.mapping``).

    Returns:
        The outcome, with skill and calibration averaged over the draws.
    """
    first = scenario["observations"]["seed"]
    draws = scenario["observations"]["draws"]
    scores = [
        _run_draw(scenario, variant, first + draw, interpolate) for draw in range(draws)
    ]
    skill = float(np.mean([score[0] for score in scores]))
    calibration = float(np.mean([score[1] for score in scores]))
    expected = scenario["expected"]
    low, high = expected["calibration"]
    min_skill = variant.get("min_skill", expected["min_skill"])
    passed = skill >= min_skill and low <= calibration <= high
    return Outcome(variant["id"], variant["expect"], skill, calibration, passed)


def _run_draw(
    scenario: Entry, variant: Entry, seed: int, interpolate: Interpolator
) -> tuple[float, float]:
    """Run the ``interpolate`` parse on one draw of one variant.

    Algorithm:
        1. Truth: draw the field at the cells and at the measurements from one
           Gaussian with the true covariance.
        2. Generator: add noise to the measurements; add the variant's outliers.
        3. Parse: for each group keep the measurements flagged good; then map
           with local optimal interpolation under the variant's assumed ℓ.
        4. Compare x̂ and v with the truth on the grid, or at the points of a
           withheld group.

    Returns:
        Skill 1 − mean((x̂ − x)²) / σ² and calibration mean(z²) for this draw.
    """
    truth, grid = scenario["truth"], scenario["grid"]
    observations, mapping = scenario["observations"], scenario["mapping"]
    rng = np.random.default_rng(seed)
    prior_variance = truth["standard_deviation"] ** 2
    noise_variance = observations["noise"] ** 2

    # --- truth ---
    axis = (np.arange(grid["cells_per_side"]) + 0.5) * grid["cell_size_m"]
    domain_size = grid["cells_per_side"] * grid["cell_size_m"]
    east, north = np.meshgrid(axis, axis)
    grid_locations = einx.id("row col, row col -> (row col) (1 + 1)", east, north)
    if observations["generator"] == "scattered_sampler":
        soundings = scenario["soundings"]
        groups = soundings["overpasses"]
        obs_locations, group = make_soundings(
            groups, soundings["points_per_overpass"], domain_size, rng
        )
    else:
        tracks = scenario["tracks"]
        groups = tracks["satellites"]
        obs_locations, group = make_tracks(
            groups,
            tracks["tracks_per_satellite"],
            tracks["points_per_track"],
            domain_size,
            rng,
        )
    cell_count = grid_locations.shape[0]
    all_locations = np.concatenate([grid_locations, obs_locations])
    true_covariance = matern32_covariance(
        all_locations, all_locations, truth["length_scale_m"], prior_variance
    )
    # x = L ξ,  L Lᵀ = K,  ξ ∼ 𝒩(0, I)
    jitter = 1e-9 * prior_variance * np.eye(all_locations.shape[0])
    factor = np.linalg.cholesky(true_covariance + jitter)
    field = factor @ rng.standard_normal(all_locations.shape[0])
    true_grid = field[:cell_count]
    true_obs = field[cell_count:]

    # --- generator ---
    # y = x + ε,  ε ∼ 𝒩(0, σ_ε²)
    obs_values = true_obs + observations["noise"] * rng.standard_normal(
        true_obs.shape[0]
    )
    flags = np.zeros(true_obs.shape[0], dtype=int)
    outliers = variant.get("outliers")
    if outliers is not None:
        candidates = np.flatnonzero(group == outliers["group"])
        count = int(outliers["fraction"] * candidates.shape[0])
        hit = rng.choice(candidates, size=count, replace=False)
        obs_values[hit] += outliers["offset"]
        if outliers["flagged"]:
            flags[hit] = 1
    withheld = variant.get("withhold_group")

    # --- parse: for each group select valid; then map ---
    kept = []
    for index in range(groups):
        if index == withheld:
            continue
        # S = {i : flag_i = 0} within this group
        valid = np.flatnonzero((group == index) & (flags == 0))
        kept.append(valid)
    used = np.concatenate(kept)
    if withheld is None:
        targets = grid_locations
        reference = true_grid
        reference_noise = 0.0
    else:
        held = np.flatnonzero(group == withheld)
        targets = obs_locations[held]
        reference = obs_values[held]
        reference_noise = noise_variance
    assumed_length = mapping["length_scale_m"] * variant.get("length_scale_factor", 1.0)
    mean, variance = interpolate(
        obs_values[used],
        obs_locations[used],
        targets,
        assumed_length,
        prior_variance,
        noise_variance,
        mapping["neighbours"],
    )

    # --- compare ---
    error = mean - reference
    # skill = 1 − mean(e²) / σ²
    skill = 1.0 - float(np.mean(error**2)) / (prior_variance + reference_noise)
    # z² = e² / (v + σ_ref²): 1 on average when v is right
    calibration = float(np.mean(error**2 / (variance + reference_noise)))
    return skill, calibration


def run_scenario(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    interpolate: Interpolator = local_optimal_interpolation,
) -> list[Outcome]:
    """Run every variant of the scenario."""
    del knowledge_base
    return [
        run_variant(scenario, variant, interpolate) for variant in scenario["variants"]
    ]
