"""The steps of the methane flux parse, written in NumPy as the knowledge base's
notation states them.
"""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Bool, Float
from scipy import ndimage

from geobench.experiment.backends.steps import Steps


def matched_filter(
    samples: Float[np.ndarray, "cell channel"],
    target: Float[np.ndarray, " channel"],
    valid: Bool[np.ndarray, " cell"],
    passes: int = 3,
) -> tuple[Float[np.ndarray, " cell"], float]:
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
) -> tuple[float, Float[np.ndarray, " transect"]]:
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
