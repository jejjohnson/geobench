"""Mapping scenarios: a random field of known covariance, scattered measurements of
it, and the ``interpolate`` parse.

The steps are plain NumPy notations of the strategies the parse selects:
``flag_predicate`` for each group of measurements, then
``local_optimal_interpolation``. A group is whatever the sentence repeats over: a
satellite for sea level, an overpass for methane columns. The runner knows no
field: units and sizes come from the scenario.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import einx
import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float, Int
from scipy import spatial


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


def matern32_covariance(
    first: Float[np.ndarray, "row coord"],
    second: Float[np.ndarray, "col coord"],
    length_scale: float,
    variance: float,
) -> Float[np.ndarray, "row col"]:
    """Matérn-3/2 covariance between two sets of points.

    k(d) = σ² (1 + √3 d / ℓ) exp(−√3 d / ℓ),  d = ‖s − s′‖

    Args:
        first: Positions s   [m].
        second: Positions s′   [m].
        length_scale: ℓ   [m].
        variance: σ²   [value²].

    Returns:
        The covariance matrix   [value²].

    Examples:
        >>> import numpy as np
        >>> points = np.array([[0.0, 0.0], [3.0, 4.0]])
        >>> covariance = matern32_covariance(points, points, 5.0, 2.0)
        >>> covariance.shape
        (2, 2)
        >>> bool(np.allclose(np.diag(covariance), 2.0))
        True
    """
    # s − s′   [m]
    offset = einx.subtract("row coord, col coord -> row col coord", first, second)
    # d = ‖s − s′‖   [m]
    distance = np.sqrt(einx.sum("row col [coord]", offset**2))
    # √3 d / ℓ   [1]
    scaled = np.sqrt(3.0) * distance / length_scale
    # k = σ² (1 + √3 d / ℓ) exp(−√3 d / ℓ)   [value²]
    covariance = variance * (1.0 + scaled) * np.exp(-scaled)
    return covariance


def make_tracks(
    satellites: int,
    tracks_per_satellite: int,
    points_per_track: int,
    domain_size: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "obs coord"], Int[np.ndarray, obs]]:
    """Ground tracks as straight lines that cross the domain from south to north.

    Tracks alternate between leaning east and leaning west, like ascending and
    descending passes, and start at a random position along the southern edge.

    Args:
        satellites: Number of satellites.
        tracks_per_satellite: Tracks each satellite contributes.
        points_per_track: Measurements along each track before clipping.
        domain_size: Side of the square domain   [m].
        rng: Random generator.

    Returns:
        The position of every measurement inside the domain   [m], and the index of
        the satellite that made it.
    """
    locations = []
    owners = []
    northing = np.linspace(0.0, domain_size, points_per_track)
    for satellite in range(satellites):
        for track in range(tracks_per_satellite):
            lean = 0.4 if track % 2 == 0 else -0.4
            start = rng.uniform(-0.2, 1.2) * domain_size
            easting = start + lean * northing
            inside = (easting >= 0.0) & (easting <= domain_size)
            track_locations = einx.id("obs, obs -> obs (1 + 1)", easting, northing)
            locations.append(track_locations[inside])
            owners.append(np.full(int(inside.sum()), satellite))
    return np.concatenate(locations), np.concatenate(owners)


def make_soundings(
    overpasses: int,
    points_per_overpass: int,
    domain_size: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "obs coord"], Int[np.ndarray, obs]]:
    """Soundings scattered over the domain, as an imaging sounder leaves after clouds.

    Each overpass contributes points drawn uniformly over the square domain.

    Args:
        overpasses: Number of overpasses.
        points_per_overpass: Soundings each overpass contributes.
        domain_size: Side of the square domain   [m].
        rng: Random generator.

    Returns:
        The position of every sounding   [m], and the index of its overpass.
    """
    count = overpasses * points_per_overpass
    locations = rng.uniform(0.0, domain_size, (count, 2))
    owners = np.repeat(np.arange(overpasses), points_per_overpass)
    return locations, owners


def optimal_interpolation(
    obs_values: Float[np.ndarray, obs],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    length_scale: float,
    prior_variance: float,
    noise_variance: float,
) -> tuple[Float[np.ndarray, cell], Float[np.ndarray, cell]]:
    """Best linear unbiased estimate of a zero-mean field, with its error variance.

    x̂ = K_gX (K_XX + σ_ε² I)⁻¹ y,  v = σ² − diag(K_gX (K_XX + σ_ε² I)⁻¹ K_Xg)

    Algorithm:
        1. Build K_XX between observations and K_gX from cells to observations.
        2. Solve (K_XX + σ_ε² I) W = K_Xg once for all cells.
        3. x̂ = Wᵀ y and v = σ² − Σ_obs K_gX ⊙ Wᵀ.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [m].
        grid_locations: Positions of the cells   [m].
        length_scale: ℓ of the assumed Matérn-3/2 covariance   [m].
        prior_variance: σ²   [value²].
        noise_variance: σ_ε²   [value²].

    Returns:
        x̂   [value] and v   [value²] for every cell.

    Examples:
        With no noise the estimate returns the observation at its own location:

        >>> import numpy as np
        >>> where = np.array([[0.0, 0.0], [50.0, 0.0]])
        >>> values = np.array([1.0, -2.0])
        >>> mean, variance = optimal_interpolation(values, where, where, 30.0, 4.0, 0.0)
        >>> bool(np.allclose(mean, values))
        True
        >>> bool(np.allclose(variance, 0.0))
        True
    """
    obs_count = obs_values.shape[0]
    # K_XX + σ_ε² I
    obs_covariance = matern32_covariance(
        obs_locations, obs_locations, length_scale, prior_variance
    )
    noisy_covariance = obs_covariance + noise_variance * np.eye(obs_count)
    # K_Xg
    cross_covariance = matern32_covariance(
        obs_locations, grid_locations, length_scale, prior_variance
    )
    # W = (K_XX + σ_ε² I)⁻¹ K_Xg
    weights = np.linalg.solve(noisy_covariance, cross_covariance)
    # x̂ = Wᵀ y
    mean = einx.dot("obs cell, obs -> cell", weights, obs_values)
    # v = σ² − Σ_obs K_Xg ⊙ W
    explained = einx.sum("[obs] cell", cross_covariance * weights)
    variance = prior_variance - explained
    return mean, variance


def local_optimal_interpolation(
    obs_values: Float[np.ndarray, obs],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    length_scale: float,
    prior_variance: float,
    noise_variance: float,
    neighbours: int,
) -> tuple[Float[np.ndarray, cell], Float[np.ndarray, cell]]:
    """Optimal interpolation of each cell from its nearest observations only.

    For each cell g: x̂_g and v_g from ``optimal_interpolation`` on X′, the m
    observations nearest to g.

    The dense solve costs M³; this costs N m³, which is what makes a map with
    tens of thousands of observations affordable.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [m].
        grid_locations: Positions of the cells   [m].
        length_scale: ℓ   [m].
        prior_variance: σ²   [value²].
        noise_variance: σ_ε²   [value²].
        neighbours: m, the number of observations used per cell.

    Returns:
        x̂   [value] and v   [value²] for every cell.
    """
    tree = spatial.cKDTree(obs_locations)
    used = min(neighbours, obs_values.shape[0])
    _, nearest = tree.query(grid_locations, k=used)
    cell_count = grid_locations.shape[0]
    mean = np.zeros(cell_count)
    variance = np.zeros(cell_count)
    for cell in range(cell_count):
        chosen = nearest[cell]
        cell_location = grid_locations[cell : cell + 1]
        cell_mean, cell_variance = optimal_interpolation(
            obs_values[chosen],
            obs_locations[chosen],
            cell_location,
            length_scale,
            prior_variance,
            noise_variance,
        )
        mean[cell] = cell_mean[0]
        variance[cell] = cell_variance[0]
    return mean, variance


Interpolator = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float, float, float, int],
    tuple[np.ndarray, np.ndarray],
]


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
            (``kbbench._src.mapping_geostack``).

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
