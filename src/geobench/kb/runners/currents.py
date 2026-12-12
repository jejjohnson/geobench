"""The currents scenario: sea level maps drawn from a Matérn field with known slopes,
and the surface currents a plan derives from them, scored against the currents the
truth's balance gives.

The ocean's balance is geostrophy away from the equator and the β-plane balance near
it, blended as blended_beta_plane_geostrophy states, so a method that holds only away
from the equator is scored where it does not.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import costs, ocean
from geobench.worlds.referees.fourier_field import matern_fourier_draw


METRES_PER_DEGREE = 111_195.0


@dataclasses.dataclass(frozen=True)
class Draw:
    """One map and the currents the truth balances it with.

    Args:
        latitude: φ of each cell   [°].
        height: η̂, the map the solver is given   [m].
        u: The true eastward current   [m s⁻¹].
        v: The true northward current   [m s⁻¹].
    """

    latitude: Float[np.ndarray, "y x"]
    height: Float[np.ndarray, "y x"]
    u: Float[np.ndarray, "y x"]
    v: Float[np.ndarray, "y x"]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How well a variant's currents and their error bars matched the truth.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        skill: 1 − Σ (û − u)² / Σ u², over both components and every draw.
        calibration: √(mean ((û − u) / σ_u)²): 1 when the error bars are right.
        passed: Whether ``calibration`` lies within the scenario's limits.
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


def draw_map(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, seed: int
) -> Draw:
    """One draw of the truth, its balanced currents, and the noisy map of it."""
    grid = {**scenario["grid"], **variant.get("grid", {})}
    truth = {**scenario["truth"], **variant.get("truth", {})}
    blended = knowledge_base["blended_beta_plane_geostrophy"]["settings"]
    gravity = blended["gravity"]
    rows, columns, spacing = grid["rows"], grid["columns"], grid["spacing_m"]
    rng = np.random.default_rng(seed)
    # --- referee: η and its derivatives at the cell centres ---
    north = (np.arange(rows) + 0.5) * spacing
    east = (np.arange(columns) + 0.5) * spacing
    north_grid, east_grid = np.meshgrid(north, east, indexing="ij")
    points = np.column_stack([east_grid.ravel(), north_grid.ravel()])
    field = matern_fourier_draw(
        points,
        truth["length_scale_m"],
        truth["sd_m"] ** 2,
        truth["smoothness"],
        truth["features"],
        rng,
    )
    shape = (rows, columns)
    latitude = grid["south_latitude"] + north_grid / METRES_PER_DEGREE
    slope_x = field.gradient[:, 0].reshape(shape)
    slope_y = field.gradient[:, 1].reshape(shape)
    curvature_yy = field.hessian[:, 1, 1].reshape(shape)
    curvature_xy = field.hessian[:, 0, 1].reshape(shape)
    # --- the balance: f-plane away from the equator, β-plane at it ---
    radians = np.deg2rad(latitude)
    coriolis = ocean.coriolis(latitude)
    # β = 2Ω cos φ / a
    beta = 2.0 * ocean.EARTH_ROTATION * np.cos(radians) / costs.EARTH_RADIUS
    # W = exp(−(φ / φ₀)²)
    weight = np.exp(-((latitude / blended["blend_width_degrees"]) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        u_f = np.where(coriolis != 0.0, -gravity / coriolis * slope_y, 0.0)
        v_f = np.where(coriolis != 0.0, gravity / coriolis * slope_x, 0.0)
    u_beta = -gravity / beta * curvature_yy
    v_beta = gravity / beta * curvature_xy
    # u = W u_β + (1 − W) u_f
    u = weight * u_beta + (1.0 - weight) * u_f
    v = weight * v_beta + (1.0 - weight) * v_f
    # --- generator: the map the solver is given ---
    error = truth["map_error_m"] * rng.standard_normal(shape)
    height = field.values.reshape(shape) + error
    return Draw(latitude, height, u, v)


def derived_currents(
    knowledge_base: KnowledgeBase, strategy: str, draw: Draw, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """The currents a strategy derives from a map, with the settings it declares.

    Raises:
        KeyError: If the bench has no notation of the strategy.
    """
    settings = knowledge_base[strategy]["settings"]
    if strategy == "f_plane_geostrophy":
        return ocean.f_plane_geostrophy(
            draw.height, draw.latitude, spacing, settings["gravity"]
        )
    if strategy == "blended_beta_plane_geostrophy":
        return costs.blended_beta_plane_geostrophy(
            draw.height, draw.latitude, spacing, settings["blend_width_degrees"]
        )
    raise KeyError(f"the currents bench has no notation of {strategy}")


def selected_strategy(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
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


def _skill(errors: list[np.ndarray], truths: list[np.ndarray]) -> float:
    # 1 − Σ (û − u)² / Σ u²
    squared_error = sum(float(np.sum(error**2)) for error in errors)
    squared_truth = sum(float(np.sum(truth**2)) for truth in truths)
    return 1.0 - squared_error / squared_truth


def run_variant(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, strategy: str
) -> Outcome:
    """Derive the currents of every draw of a variant and score them."""
    if strategy != "f_plane_geostrophy":
        raise KeyError(f"the currents bench has no error of {strategy}")
    grid = {**scenario["grid"], **variant.get("grid", {})}
    truth = {**scenario["truth"], **variant.get("truth", {})}
    spacing = grid["spacing_m"]
    gravity = knowledge_base[strategy]["settings"]["gravity"]
    errors, truths, scaled = [], [], []
    for number in range(scenario["draws"]["count"]):
        draw = draw_map(
            knowledge_base, scenario, variant, scenario["draws"]["seed"] + number
        )
        u, v = derived_currents(knowledge_base, strategy, draw, spacing)
        sigma_u, sigma_v = ocean.f_plane_geostrophy_error(
            draw.latitude, spacing, truth["map_error_m"], gravity
        )
        errors += [u - draw.u, v - draw.v]
        truths += [draw.u, draw.v]
        # z = (û − u) / σ_u
        scaled += [(u - draw.u) / sigma_u, (v - draw.v) / sigma_v]
    # √(mean z²) over both components, every cell and every draw
    calibration = float(
        np.sqrt(np.mean(np.concatenate([(z**2).ravel() for z in scaled])))
    )
    expected = scenario["expected"]
    low, high = expected["calibration_between"]
    passed = low <= calibration <= high
    skill = _skill(errors, truths)
    return Outcome(variant["id"], variant["expect"], skill, calibration, passed)


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Run every variant with the strategy selection chose."""
    strategy = selected_strategy(knowledge_base, scenario)
    return [
        run_variant(knowledge_base, scenario, variant, strategy)
        for variant in scenario["variants"]
    ]


def measure_skill(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> dict[str, dict[str, float]]:
    """Each measured strategy's skill on each measured variant.

    This is what the knowledge base reads, through an ``exercised_in`` pointer.
    """
    measure = scenario["measure"]
    variants = {variant["id"]: variant for variant in scenario["variants"]}
    found: dict[str, dict[str, float]] = {}
    for strategy in measure["strategies"]:
        found[strategy] = {}
        for name in measure["variants"]:
            variant = variants[name]
            grid = {**scenario["grid"], **variant.get("grid", {})}
            errors, truths = [], []
            for number in range(scenario["draws"]["count"]):
                seed = scenario["draws"]["seed"] + number
                draw = draw_map(knowledge_base, scenario, variant, seed)
                u, v = derived_currents(
                    knowledge_base, strategy, draw, grid["spacing_m"]
                )
                errors += [u - draw.u, v - draw.v]
                truths += [draw.u, draw.v]
            found[strategy][name] = _skill(errors, truths)
    return found
