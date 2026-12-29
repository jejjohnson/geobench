"""Three diagnostics of a map with a front: where the front lies, how sharp the map is,
and which wavelengths hold the error."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from jaxtyping import Float

from geobench.core.fields import ForecastMaps
from geobench.kb.backends.numpy.fields import steepness
from geobench.kb.backends.numpy.ocean import METRES_PER_DEGREE


Maps = Float[np.ndarray, "time y x"]
KM_PER_DEGREE = METRES_PER_DEGREE / 1000


def cell_size(
    latitudes: Float[np.ndarray, " y"], longitudes: Float[np.ndarray, " x"]
) -> tuple[float, float]:
    """(Δy, Δx) of a regular grid, Δx at its middle latitude   [km].

    Examples:
        >>> cell_size(np.array([59.0, 60.0, 61.0]), np.array([0.0, 1.0]))
        (111.195, 55.5975)
    """
    north = float(np.mean(np.diff(latitudes))) * KM_PER_DEGREE
    east = float(np.mean(np.diff(longitudes))) * KM_PER_DEGREE
    return north, float(round(east * np.cos(np.deg2rad(np.mean(latitudes))), 9))


def front_shifts(
    slopes: Maps, true_slopes: Maps, spacing: tuple[float, float]
) -> Float[np.ndarray, " time"]:
    """dₜ = ‖sₜ ⊙ (Δy, Δx)‖, sₜ the shift that best lines up |∇T̂| with |∇T|   [km].

    The shift is in whole cells, one for the whole map. It is taken on the slopes and
    not on the temperature, whose contrast across the box hides a shift.

    Args:
        slopes: |∇T̂|, the steepness of the forecast maps.
        true_slopes: |∇T|, that of the true ones.
        spacing: (Δy, Δx)   [km].
    """
    from diagnostix import skill

    # s, in cells (time, 2)
    shift = skill.phase_shift_error(slopes, true_slopes, axes=(-2, -1)).shift
    return np.hypot(shift[:, 0] * spacing[0], shift[:, 1] * spacing[1])


def front_displacement(
    slopes: Maps, true_slopes: Maps, spacing: tuple[float, float]
) -> float:
    """d = medianₜ dₜ, the typical one of ``front_shifts``   [km]."""
    return float(np.median(front_shifts(slopes, true_slopes, spacing)))


def sharpness_ratio(slopes: Maps, true_slopes: Maps, quantile: float) -> float:
    """r = Q_q(|∇T̂|) / Q_q(|∇T|), wherever the steep cells lie; 1 is right.

    Examples:
        >>> true = np.arange(8.0).reshape(1, 2, 4)
        >>> sharpness_ratio(0.5 * true[..., ::-1], true, 0.9)
        0.5
    """
    found = np.quantile(slopes, quantile)
    return float(found / np.quantile(true_slopes, quantile))


def mean_spectrum(
    maps: Float[np.ndarray, "time y x"], spacing: tuple[float, float]
) -> tuple[Float[np.ndarray, " wavenumber"], Float[np.ndarray, " wavenumber"]]:
    """The isotropic power spectrum of maps without holes, its mean over time.

    Args:
        maps: One map each time   [value].
        spacing: The sides of a cell, y first   [km].

    Returns:
        The wavenumber [cycle/km] and the power [value² per cycle/km].
    """
    from diagnostix import spectra

    found = spectra.isotropic_spectrum(maps, spacing)
    return np.asarray(found.wavenumber), np.asarray(found.power).mean(axis=0)


def error_by_scale(
    prediction: Maps,
    reference: Maps,
    spacing: tuple[float, float],
    edges_km: Sequence[float],
) -> list[float]:
    """The root mean square error in bands of wavelength, longest first   [unit of T].

    The squares of the bands add up to the mean squared error. The box is taken as
    periodic, so its edges add some error to every band.

    Args:
        prediction: T̂.
        reference: T.
        spacing: (Δy, Δx)   [km].
        edges_km: The wavelengths that separate the bands, longest first   [km].
    """
    from diagnostix import skill

    # wavenumbers in cycles per km
    edges = [0.0, *(1.0 / edge for edge in edges_km), np.inf]
    bands = list(itertools.pairwise(edges))
    by_map = skill.band_rmse(prediction, reference, spacing, bands)
    return np.sqrt(np.mean(by_map**2, axis=0)).tolist()


def band_names(edges_km: Sequence[float]) -> list[str]:
    """The key of each band of ``error_by_scale``.

    Examples:
        >>> band_names([400, 150])
        ['error_above_400_km', 'error_150_to_400_km', 'error_below_150_km']
    """
    between = zip(edges_km[1:], edges_km[:-1], strict=True)
    return [
        f"error_above_{edges_km[0]}_km",
        *(f"error_{short}_to_{long}_km" for short, long in between),
        f"error_below_{edges_km[-1]}_km",
    ]


def diagnose(
    prediction: Maps,
    reference: Maps,
    latitudes: Float[np.ndarray, " y"],
    longitudes: Float[np.ndarray, " x"],
    quantile: float,
    edges_km: Sequence[float],
) -> dict[str, float]:
    """Every diagnostic of one set of maps, and their root mean square error.

    Raises:
        ValueError: If a map has a gap, which no diagnostic here can see past.
    """
    if not (np.isfinite(prediction).all() and np.isfinite(reference).all()):
        raise ValueError("a map has a gap")
    spacing = cell_size(latitudes, longitudes)
    slopes = steepness(prediction, latitudes, longitudes)
    true_slopes = steepness(reference, latitudes, longitudes)
    by_scale = error_by_scale(prediction, reference, spacing, edges_km)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - reference) ** 2))),
        "front_displacement": front_displacement(slopes, true_slopes, spacing),
        "sharpness_ratio": sharpness_ratio(slopes, true_slopes, quantile),
        **dict(zip(band_names(edges_km), by_scale, strict=True)),
    }


def diagnose_variant(fields: ForecastMaps, diagnostics: dict) -> dict[str, float]:
    """The diagnostics of the method and, as ``baseline_…``, of its rival, over all the
    maps and in each held-out part.

    Args:
        fields: The maps a scenario saved for the variant.
        diagnostics: The block of that name in ``configs/scores/<scenario>.yaml``.

    Raises:
        ValueError: If a map has a gap.
    """
    settings = {
        "quantile": diagnostics["sharpness_ratio"]["quantile"],
        "edges_km": diagnostics["error_by_scale"]["edges_km"],
    }
    parts = {"": slice(None)}
    parts |= {
        f"_split_{split}": fields.splits == split
        for split in sorted(set(fields.splits.tolist()))
    }
    found = {}
    for prefix, maps in (("", fields.prediction), ("baseline_", fields.rival)):
        for suffix, chosen in parts.items():
            values = diagnose(
                maps[chosen],
                fields.reference[chosen],
                fields.latitudes,
                fields.longitudes,
                **settings,
            )
            found |= {f"{prefix}{name}{suffix}": v for name, v in values.items()}
    return found
