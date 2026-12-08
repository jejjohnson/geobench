"""The methane steps, run by radtrax and plumax in place of NumPy.

Each function here calls the radtrax or plumax name that
``kb/implementation/geostack.yaml`` links its strategy to, so a bench run with
these steps executes the links.
Both are imported inside the functions: the knowledge base's own tools do not
need them. Install them with the ``geostack`` extra.

radtrax computes in JAX, which defaults to 32-bit floats. ``retrieve`` switches
JAX to 64-bit for the process, so the comparison with NumPy is like for like.

The bench grid is ``(along, cross)`` with the wind along the first axis. plumax
reads a north-up image ``(y, x)``, so the grid is turned to put the wind along +x
(east), with the source at the origin of a projected CRS in metres.
"""

from __future__ import annotations

from typing import Any

import einx
import numpy as np
from jaxtyping import Bool, Float

from kbbench._src.methane import Steps


# Any projected CRS in metres serves: the bench grid has no place on Earth.
BENCH_CRS = "EPSG:32629"
# Defaults of the threshold_mask strategy, as in the NumPy bench.
THRESHOLD_SIGMAS = 2.0
DILATE_CELLS = 3
MIN_AREA_CELLS = 50
TRANSECTS = 10


def _transform(shape: tuple[int, int], cell_size: float, source_along: int) -> Any:
    """Affine transform of the turned grid: wind along +x, source at x = 0."""
    from affine import Affine

    _, cross = shape
    # x of the west edge, so that the source sits at x = 0
    west = -source_along * cell_size
    # y of the north edge, so that row cross // 2 is centred on y = 0
    north = (cross // 2 + 0.5) * cell_size
    return Affine(cell_size, 0.0, west, 0.0, -cell_size, north)


def _carrier(
    field: np.ndarray, cell_size: float, source_along: int, fill_value: Any
) -> Any:
    """GeoArray ``(y, x)`` of a bench field ``(along, cross)``."""
    from geoarray import GeoArray

    image = einx.id("along cross -> cross along", field)
    transform = _transform(field.shape, cell_size, source_along)
    return GeoArray(
        image,
        transform=transform,
        crs=BENCH_CRS,
        fill_value=fill_value,
        dims=("y", "x"),
    )


BACKGROUND_PASSES = 3


def retrieve(
    samples: Float[np.ndarray, "cell channel"],
    target: Float[np.ndarray, channel],
    valid: Bool[np.ndarray, cell],
) -> tuple[Float[np.ndarray, cell], float]:
    """Matched-filter column, by radtrax's background estimators and filter.

    α̂ = (y − μ)ᵀ Σ⁻¹ t / (tᵀ Σ⁻¹ t),  σ_α = (tᵀ Σ⁻¹ t)^(−1/2)

    Algorithm:
        1. μ by ``estimate_mean`` and Σ by ``estimate_cov_empirical`` from the
           observed cells currently counted as background.
        2. α̂ for every cell by ``apply_image``, and σ_α by ``score_std``.
        3. Drop cells with α̂ above 3 σ_α from the background and repeat.

    radtrax has the pieces and not the loop: the three passes are this function's,
    as they are the NumPy bench's.

    Returns:
        α̂, zero where the cell was not observed, and σ_α.
    """
    import jax
    from radtrax.retrieval.matched_filter import (
        apply_image,
        estimate_cov_empirical,
        estimate_mean,
        score_std,
    )

    jax.config.update("jax_enable_x64", True)
    # radtrax reads a scene (H, W, band): the cells become one column of pixels
    cube = einx.id("cell channel -> cell 1 channel", samples)
    background = valid
    amount = np.zeros(samples.shape[0])
    amount_noise = 0.0
    for _ in range(BACKGROUND_PASSES):
        # μ = mean of the background spectra
        mean = estimate_mean(cube[background])
        # Σ from the background: the mask names the pixels to leave out
        excluded = einx.id("cell -> cell 1", ~background)
        covariance = estimate_cov_empirical(cube, mean, mask=excluded)
        # α̂ = (y − μ)ᵀ Σ⁻¹ t / (tᵀ Σ⁻¹ t)
        score = np.asarray(apply_image(cube, mean, covariance, target))
        # σ_α = (tᵀ Σ⁻¹ t)^(−1/2)
        amount_noise = float(score_std(covariance, target))
        amount = np.where(valid, einx.id("cell 1 -> cell", score), 0.0)
        background = valid & (amount < 3.0 * amount_noise)
    return amount, amount_noise


def convert(
    column: Float[np.ndarray, "along cross"], factor: float
) -> Float[np.ndarray, "along cross"]:
    """Column in ppm m to column mass, by ``plumax.geo.convert_column_units``.

    Ω = c α with c = 10⁻⁶ M p / (R T) at plumax's default air.

    Raises:
        ValueError: If plumax's factor and the clause's differ by more than 0.1 %.
    """
    from plumax.geo.plume_array import convert_column_units

    # c of the code, from one ppm m
    code_factor = float(convert_column_units(np.asarray(1.0)))
    if abs(code_factor - factor) > 1e-3 * factor:
        raise ValueError(
            f"plumax converts with {code_factor:.4e}, the clause with {factor:.4e}"
        )
    # Ω = c α   [kg m⁻²]
    return np.asarray(convert_column_units(column))


def mask(
    column_mass: Float[np.ndarray, "along cross"],
    valid: Bool[np.ndarray, "along cross"],
) -> Bool[np.ndarray, "along cross"]:
    """Plume cells, by ``plumax.geo.plume_mask`` and ``plumax.vetting`` dilation.

    m = dilate_n(components of (a > median + k σ) of at least 50 cells),
    σ = 1.4826 · median(|a − median(a)|)

    plumax keeps every component of at least ``min_area_px`` cells, where the NumPy
    bench keeps the largest one, and joins cells over corners (8 neighbours) where
    the NumPy bench joins over edges (4).
    """
    from plumax.geo.plume_array import plume_mask
    from plumax.vetting._src.morphology import dilate

    observed = column_mass[valid]
    centre = np.median(observed)
    # σ = 1.4826 · MAD
    background_scale = 1.4826 * np.median(np.abs(observed - centre))
    # a > median + k σ
    threshold = float(centre + THRESHOLD_SIGMAS * background_scale)
    hidden_as_nan = np.where(valid, column_mass, np.nan)
    core = plume_mask(hidden_as_nan, threshold=threshold, min_area_px=MIN_AREA_CELLS)
    grown = np.asarray(dilate(core, DILATE_CELLS))
    return grown & valid


def _source_along(mask_cells: Bool[np.ndarray, "along cross"]) -> int:
    """Along-wind index of the first row the mask touches.

    The parse is not given the source's position, so this row stands in for it.
    """
    rows_touched = np.flatnonzero(einx.any("along [cross]", mask_cells))
    return int(rows_touched[0]) if rows_touched.size else 0


def quantify_ime(
    column_mass: Float[np.ndarray, "along cross"],
    mask_cells: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
    cell_noise: float,
) -> tuple[float, float]:
    """Flux by ``plumax.geo.IMEEstimate``, and the relative noise of its mass.

    Q̂ = U · IME / L, with L the largest distance between two cells of the mask.
    """
    from plumax.geo import IMEEstimate

    source_along = _source_along(mask_cells)
    enhancement = _carrier(column_mass, cell_size, source_along, fill_value=np.nan)
    plume = _carrier(mask_cells, cell_size, source_along, fill_value=None)
    result = IMEEstimate(wind_speed=wind_speed, length_method="max_axis")(
        enhancement, plume
    )
    plume_mass = result["ime_kg"]
    # σ_IME = σ_Ω h² √n   [kg]
    mass_noise = cell_noise * cell_size**2 * np.sqrt(mask_cells.sum())
    relative_noise = mass_noise / plume_mass if plume_mass > 0.0 else np.inf
    return float(result["emission_rate_kg_s"]), float(relative_noise)


def quantify_cross_section(
    column_mass: Float[np.ndarray, "along cross"],
    mask_cells: Bool[np.ndarray, "along cross"],
    wind_speed: float,
    cell_size: float,
    cell_noise: float,
) -> tuple[float, float]:
    """Flux by ``plumax.geo.CrossSectionalFlux``: the mean over its transects.

    Q̂ = mean_k Q_k, with Q_k the flux through transect k at d_k = k Δ_d downwind.

    plumax places transects at a fixed spacing from the source. Δ_d is set to the
    mask's along-wind extent over K + 1, so no transect sits on the mask's tip.
    """
    from plumax.geo import CrossSectionalFlux

    rows_touched = np.flatnonzero(einx.any("along [cross]", mask_cells))
    if rows_touched.size == 0:
        return 0.0, np.inf
    source_along = int(rows_touched[0])
    extent = cell_size * rows_touched.size
    enhancement = _carrier(column_mass, cell_size, source_along, fill_value=np.nan)
    plume = _carrier(mask_cells, cell_size, source_along, fill_value=None)
    table = CrossSectionalFlux(
        source=(0.0, 0.0),
        wind_u=wind_speed,
        wind_v=0.0,
        n_transects=TRANSECTS,
        transect_spacing_m=extent / (TRANSECTS + 1),
    )(enhancement, plume)
    fluxes = table["flux_kg_s"].to_numpy()
    # Q̂ = mean_k Q_k   [kg s⁻¹]
    flux = float(np.mean(fluxes))
    if flux <= 0.0:
        return flux, np.inf
    # standard error of the mean over K transects, as if they were independent
    scatter = np.std(fluxes, ddof=1) / np.sqrt(fluxes.size)
    return flux, float(scatter / flux)


GEOSTACK_STEPS = Steps(
    name="geostack",
    retrieve=retrieve,
    convert=convert,
    mask=mask,
    quantify={
        "ime_flux": quantify_ime,
        "cross_sectional_flux": quantify_cross_section,
    },
)
