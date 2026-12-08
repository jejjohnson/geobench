"""The methane flux scenario: a Gaussian-plume referee, a simulated scene and the
accepted parse.

The steps below are plain NumPy notations of the strategies the accepted parse can
select: ``matched_filter``, ``scale_by_constant``, ``threshold_mask``, and
``ime_flux`` or ``cross_sectional_flux``. ``Steps`` holds them, so that another
backend can replace them (``kbbench._src.methane_geostack`` calls radtrax and
plumax).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import einx
import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float
from scipy import ndimage, special


# M of methane   [kg mol⁻¹]
METHANE_MOLAR_MASS = 0.0160425
# R   [J mol⁻¹ K⁻¹]
GAS_CONSTANT = 8.314462618


def ppm_m_to_kg_per_m2(temperature: float, pressure: float) -> float:
    """Mass of methane per area in one ppm m of air at a temperature and pressure.

    c = 10⁻⁶ M p / (R T)

    Args:
        temperature: T of the air the plume is in   [K].
        pressure: p of that air   [Pa].

    Returns:
        c   [kg m⁻² per ppm m].

    Examples:
        >>> round(ppm_m_to_kg_per_m2(288.15, 101325.0) * 1e7, 3)
        6.785
        >>> round(ppm_m_to_kg_per_m2(273.15, 101325.0) * 1e7, 3)
        7.157
    """
    # c = 10⁻⁶ M p / (R T)
    return 1e-6 * METHANE_MOLAR_MASS * pressure / (GAS_CONSTANT * temperature)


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


def gaussian_plume_column(
    source_rate: float,
    wind_speed: float,
    downwind_distance: Float[np.ndarray, along],
    crosswind_offset: Float[np.ndarray, cross],
    cell_size: float,
) -> Float[np.ndarray, "along cross"]:
    """Column mass of a steady Gaussian plume, averaged over each grid cell.

    Ω(x, y) = Q / (U h) · [Φ((y + h/2) / σ_y(x)) − Φ((y − h/2) / σ_y(x))] for x > 0,
    with σ_y(x) = 0.08 x / √(1 + 0.0001 x) (Briggs, open country, neutral).
    Averaging over the cell width h keeps the mass per metre downwind at Q / U
    even where the plume is narrower than a cell.

    Args:
        source_rate: Q   [kg s⁻¹].
        wind_speed: U   [m s⁻¹].
        downwind_distance: x of each cell centre from the source   [m].
        crosswind_offset: y of each cell centre from the plume axis   [m].
        cell_size: h   [m].

    Returns:
        Ω   [kg m⁻²]; zero upwind of the source.

    Examples:
        The mass per metre downwind is Q / U in every row past the source:

        >>> import numpy as np
        >>> along = np.array([-15.0, 15.0, 45.0])
        >>> cross = (np.arange(41) - 20) * 30.0
        >>> column = gaussian_plume_column(0.3, 3.0, along, cross, 30.0)
        >>> column.shape
        (3, 41)
        >>> import einx
        >>> line_density = einx.sum("along [cross]", column) * 30.0
        >>> bool(np.allclose(line_density, [0.0, 0.1, 0.1]))
        True
    """
    is_downwind = downwind_distance > 0.0
    distance = np.where(is_downwind, downwind_distance, 1.0)
    # σ_y = 0.08 x / √(1 + 0.0001 x)   [m]
    plume_width = 0.08 * distance / np.sqrt(1.0 + 0.0001 * distance)
    # (y ± h/2) / σ_y   [1]
    upper = einx.divide(
        "cross, along -> along cross", crosswind_offset + cell_size / 2, plume_width
    )
    lower = einx.divide(
        "cross, along -> along cross", crosswind_offset - cell_size / 2, plume_width
    )
    # Φ(upper) − Φ(lower): share of the plume's cross-section inside each cell   [1]
    cell_share = special.ndtr(upper) - special.ndtr(lower)
    # Ω = Q / (U h) · share   [kg m⁻²]
    column = source_rate / (wind_speed * cell_size) * cell_share
    column = einx.multiply("along cross, along -> along cross", column, is_downwind)
    return column


def simulate_scene(
    column_ppm_m: Float[np.ndarray, cell],
    channels: int,
    retrieval_noise: float,
    brightness_variation: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "cell channel"], Float[np.ndarray, channel]]:
    """Radiance of a scene whose only signal is a linear methane absorption.

    y = b μ + α t + ε,  b ∼ 𝒩(1, s_b²),  ε ∼ 𝒩(0, I),

    where μ is the mean spectrum, α the column and t the unit absorption spectrum.
    t is scaled so that a matched filter on the noise alone has the asked standard
    deviation: (tᵀ t)^(−1/2) = σ_α.

    Args:
        column_ppm_m: α   [ppm m].
        channels: Number of spectral channels.
        retrieval_noise: σ_α   [ppm m].
        brightness_variation: s_b, pixel-to-pixel change of surface brightness   [1].
        rng: Random generator.

    Returns:
        The radiance y and the unit absorption spectrum t, in arbitrary radiance units.
    """
    cells = column_ppm_m.shape[0]
    mean_spectrum = 50.0 + 10.0 * np.sin(np.linspace(0.0, 3.0, channels))
    # Absorption lines in a third of the channels, none elsewhere.
    line_depth = np.where(np.arange(channels) % 3 == 0, 1.0, 0.0)
    absorption_shape = -line_depth * mean_spectrum
    # t = shape / (‖shape‖ σ_α), so that (tᵀ t)^(−1/2) = σ_α
    target = absorption_shape / (np.linalg.norm(absorption_shape) * retrieval_noise)
    # b ∼ 𝒩(1, s_b²)
    brightness = 1.0 + brightness_variation * rng.standard_normal(cells)
    # b μ
    surface = einx.multiply("cell, channel -> cell channel", brightness, mean_spectrum)
    # α t
    absorption = einx.multiply("cell, channel -> cell channel", column_ppm_m, target)
    # ε ∼ 𝒩(0, I)
    noise = rng.standard_normal((cells, channels))
    radiance = surface + absorption + noise
    return radiance, target


def matched_filter(
    samples: Float[np.ndarray, "cell channel"],
    target: Float[np.ndarray, channel],
    valid: Bool[np.ndarray, cell],
    passes: int = 3,
) -> tuple[Float[np.ndarray, cell], float]:
    """Matched-filter column with the background re-estimated away from the plume.

    α̂ = (y − μ)ᵀ Σ⁻¹ t / (tᵀ Σ⁻¹ t)

    Algorithm:
        1. Estimate μ and Σ from the valid cells currently counted as background.
        2. Solve w = Σ⁻¹ t and score every cell.
        3. Drop cells with α̂ above three standard deviations from the background and
           repeat.

    A plume left inside the background statistics adds variance along t and
    shrinks every α̂, which is why one pass is not enough for a strong plume.

    Args:
        samples: y, one spectrum per cell.
        target: t, unit absorption spectrum.
        valid: Cells that were observed.
        passes: Number of background estimates.

    Returns:
        α̂ in the units of 1 / t, zero where the cell was not observed, and its
        standard deviation σ_α = (tᵀ Σ⁻¹ t)^(−1/2).
    """
    background = valid
    amount = np.zeros(samples.shape[0])
    amount_noise = 0.0
    for _ in range(passes):
        background_samples = samples[background]
        # μ = mean of the background spectra
        mean = einx.mean("[cell] channel", background_samples)
        # r = y − μ
        residual = einx.subtract("cell channel, channel -> cell channel", samples, mean)
        background_residual = residual[background]
        # Σ = rᵀ r / (N − 1)
        scatter = einx.dot(
            "cell row, cell col -> row col", background_residual, background_residual
        )
        covariance = scatter / (background_residual.shape[0] - 1)
        # w = Σ⁻¹ t
        filter_direction = np.linalg.solve(covariance, target)
        # tᵀ Σ⁻¹ t
        normalisation = einx.dot("channel, channel ->", target, filter_direction)
        # α̂ = rᵀ w / (tᵀ w)
        projection = einx.dot(
            "cell channel, channel -> cell", residual, filter_direction
        )
        amount = np.where(valid, projection / normalisation, 0.0)
        # σ_α = (tᵀ Σ⁻¹ t)^(−1/2)
        amount_noise = float(1.0 / np.sqrt(normalisation))
        background = valid & (amount < 3.0 * amount_noise)
    return amount, amount_noise


def threshold_mask(
    field: Float[np.ndarray, "along cross"],
    valid: Bool[np.ndarray, "along cross"],
    k: float = 2.0,
    dilate: int = 3,
) -> Bool[np.ndarray, "along cross"]:
    """Cells above k background standard deviations: largest connected group, then
    grown.

    m = dilate_n(largest_component(a > k σ)),  σ = 1.4826 · median(|a − median(a)|)

    The threshold cuts off the plume's faint edges, which biases any sum over the
    mask low. Growing the mask by a few cells takes the edges back in; the noise it
    adds has zero mean.

    Args:
        field: a, the field to mask.
        valid: Cells that were observed.
        k: Threshold in background standard deviations.
        dilate: Number of cells n to grow the mask by.

    Returns:
        True for the cells of the plume. All False when nothing exceeds the threshold.
    """
    observed = field[valid]
    centre = np.median(observed)
    # σ = 1.4826 · MAD: a scale the plume itself barely moves
    background_scale = 1.4826 * np.median(np.abs(observed - centre))
    above = valid & (field > centre + k * background_scale)
    labels, count = ndimage.label(above)
    if count == 0:
        return above
    sizes = ndimage.sum_labels(above, labels, index=np.arange(1, count + 1))
    largest = 1 + int(np.argmax(sizes))
    core = labels == largest
    if dilate == 0:
        return core
    grown = ndimage.binary_dilation(core, iterations=dilate)
    return grown & valid


def ime_flux(
    column_mass: Float[np.ndarray, "along cross"],
    mask: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
) -> tuple[float, float]:
    """Flux from the integrated mass enhancement, and the plume mass it rests on.

    Q̂ = U · IME / L,  IME = Σ_masked Ω h²,  L = h · (number of along-wind rows the mask
    touches)

    Args:
        column_mass: Ω   [kg m⁻²].
        mask: Cells of the plume.
        wind_speed: U   [m s⁻¹].
        cell_size: h   [m].

    Returns:
        Q̂   [kg s⁻¹] and IME   [kg]. Both are zero when the mask is empty.
    """
    # IME = Σ_masked Ω h²   [kg]
    plume_mass = float(column_mass[mask].sum()) * cell_size**2
    # L = h · rows touched   [m]
    rows_touched = einx.any("along [cross]", mask)
    plume_length = cell_size * float(rows_touched.sum())
    if plume_length == 0.0:
        return 0.0, 0.0
    # Q̂ = U · IME / L   [kg s⁻¹]
    flux = wind_speed * plume_mass / plume_length
    return flux, plume_mass


def cross_sectional_flux(
    column_mass: Float[np.ndarray, "along cross"],
    mask: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
    transects: int = 10,
) -> tuple[float, Float[np.ndarray, transect]]:
    """Flux from line integrals across the plume, and the line densities it rests on.

    λ_k = h Σ_cross m Ω on along-wind row k,  Q̂ = U · mean_k λ_k

    The transects are along-wind rows, at the middles of K equal stretches of the
    rows the mask touches.
    The wind runs along the first axis of the bench's grid, so a row is a line
    across the wind.

    Args:
        column_mass: Ω   [kg m⁻²].
        mask: m, cells of the plume.
        wind_speed: U   [m s⁻¹].
        cell_size: h   [m].
        transects: Number of rows K to read.

    Returns:
        Q̂   [kg s⁻¹] and λ   [kg m⁻¹], one per transect. Zero and empty when the
        mask is empty.
    """
    rows_touched = np.flatnonzero(einx.any("along [cross]", mask))
    if rows_touched.size == 0:
        return 0.0, np.zeros(0)
    count = min(transects, rows_touched.size)
    # row (k + ½) / K of the way along the mask: none sits on a tip of the mask,
    # where a row holds only the cells the mask was grown by
    fractions = (np.arange(count) + 0.5) / count
    positions = np.floor(fractions * rows_touched.size).astype(int)
    rows = rows_touched[positions]
    # λ_k = h Σ_cross m Ω   [kg m⁻¹]
    masked_column = np.where(mask, column_mass, 0.0)
    line_density = cell_size * einx.sum("transect [cross]", masked_column[rows])
    # Q̂ = U · mean_k λ_k   [kg s⁻¹]
    flux = wind_speed * float(np.mean(line_density))
    return flux, line_density


def _quantify_ime(
    column_mass: Float[np.ndarray, "along cross"],
    mask: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
    cell_noise: float,
) -> tuple[float, float]:
    flux, plume_mass = ime_flux(column_mass, mask, wind_speed, cell_size)
    # σ_IME = σ_Ω h² √n   [kg]
    mass_noise = cell_noise * cell_size**2 * np.sqrt(mask.sum())
    relative_noise = mass_noise / plume_mass if plume_mass > 0.0 else np.inf
    return flux, float(relative_noise)


def _quantify_cross_section(
    column_mass: Float[np.ndarray, "along cross"],
    mask: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
    cell_noise: float,
) -> tuple[float, float]:
    flux, line_density = cross_sectional_flux(column_mass, mask, wind_speed, cell_size)
    if line_density.size < 2 or flux <= 0.0:
        return flux, np.inf
    # standard error of the mean over K transects, as if they were independent
    scatter = np.std(line_density, ddof=1) / np.sqrt(line_density.size)
    return flux, float(scatter / np.mean(line_density))


Quantify = Callable[[np.ndarray, np.ndarray, float, float, float], tuple[float, float]]


@dataclasses.dataclass(frozen=True)
class Steps:
    """The steps of the parse, as one backend runs them.

    Args:
        name: Name of the backend.
        retrieve: Spectra, target and observed cells to the column in the units of
            1 / target, and its standard deviation.
        convert: Column in ppm m and the clause's factor to column mass   [kg m⁻²].
        mask: Column mass and observed cells to the plume's cells.
        quantify: By strategy name: column mass, mask, wind speed, cell size and
            the noise of one cell to the flux and its relative noise.
    """

    name: str
    retrieve: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, float]]
    convert: Callable[[np.ndarray, float], np.ndarray]
    mask: Callable[[np.ndarray, np.ndarray], np.ndarray]
    quantify: dict[str, Quantify]


NUMPY_STEPS = Steps(
    name="numpy",
    retrieve=matched_filter,
    convert=lambda column, factor: factor * column,
    mask=threshold_mask,
    quantify={
        "ime_flux": _quantify_ime,
        "cross_sectional_flux": _quantify_cross_section,
    },
)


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

    This is what a ``measured_by`` record of the strategy holds.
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
