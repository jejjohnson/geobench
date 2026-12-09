"""The referee of the methane scenarios: a steady Gaussian plume, and the unit factor
of its column.
"""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float
from scipy import special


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


def gaussian_plume_column(
    source_rate: float,
    wind_speed: float,
    downwind_distance: Float[np.ndarray, " along"],
    crosswind_offset: Float[np.ndarray, " cross"],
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
