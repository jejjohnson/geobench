"""Published sea level maps, scored by xrops as the mapping challenges score them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    import xarray as xr


def score_against_truth(maps: xr.DataArray, truth: xr.DataArray) -> dict[str, float]:
    """The row of the 2020a challenge: maps against a simulated truth.

    The maps are interpolated linearly to the days and cells of the truth.

    Args:
        maps: Sea level on `(time, lat, lon)` [m], on a grid that holds the truth's.
        truth: The truth on the days and cells that are scored [m].

    Returns:
        `mu` (one ratio over all days and cells), `sigma`, and the shortest `wavelength`
        [degrees] and `period` [days] that the maps resolve, NaN if there is none.

    Raises:
        ValueError: If the maps do not reach all of the truth.
    """
    from xrops.metrics import map_scores

    on_truth = maps.interp(time=truth["time"], lat=truth["lat"], lon=truth["lon"])
    scores = map_scores(on_truth.transpose(*truth.dims), truth)
    names = {
        "mu": "mu",
        "sigma": "sigma",
        "wavelength": "lambda_x",
        "period": "lambda_t",
    }
    return {name: float(scores[theirs]) for name, theirs in names.items()}


def on_track(maps: xr.DataArray, track: xr.Dataset, **options) -> xr.DataArray:
    """Maps at the points of a track, also where a map of the whole Earth begins.

    Args:
        maps: A field on evenly spaced `lat` and `lon`, and the other `coords`.
        track: The points, as for `score_along_track`.
        options: Those of `along_track` of xrops, such as `coords` and `method`.

    Returns:
        The values over `points`, NaN outside the maps.
    """
    from xrops.interpolate import along_track

    lon = maps["lon"].values
    whole = lon[-1] - lon[0] + 1.5 * (lon[1] - lon[0]) >= 360.0
    wrap = {"wrap_lon": "lon"} if whole else {}
    return along_track(maps, track, **wrap, **options)


def along_track_report(
    maps: xr.DataArray,
    track: xr.Dataset,
    spectrum: Mapping[str, float] | None = None,
) -> xr.Dataset:
    """What the score of `score_along_track` is made of.

    Args:
        maps: Sea level on `(time, lat, lon)` [m].
        track: The altimeter, as for `score_along_track`.
        spectrum: How the passes are cut for the spectra, as `along_track_scores` of
            xrops takes it, such as `segment_km` and `overlap`; `None` is the way of the
            2021a challenge.

    Returns:
        The scores of xrops by day and by wavenumber, with `sampled` and `seen`, the
        maps and the altimeter [m], over `points`.
    """
    from xrops.metrics import along_track_scores

    sampled = on_track(maps, track)
    scores = along_track_scores(sampled, track["ssh"], **(spectrum or {}))
    return scores.assign(sampled=sampled, seen=track["ssh"])


def score_along_track(
    maps: xr.DataArray,
    track: xr.Dataset,
    spectrum: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """The row of the 2021a challenge: maps against an altimeter they did not use.

    The maps are interpolated linearly to the altimeter's points.

    Args:
        maps: Sea level on `(time, lat, lon)` [m].
        track: The altimeter: `ssh` [m], `time`, `lat` and `lon` over `points`, in the
            box and the period that are scored.
        spectrum: As for `along_track_report`.

    Returns:
        The scores of `scores_of`.
    """
    return scores_of(along_track_report(maps, track, spectrum))


def scores_of(report: xr.Dataset) -> dict[str, float]:
    """The numbers that sum up a report of `along_track_report`.

    Args:
        report: The report of one set of maps.

    Returns:
        `mu` (the mean of daily ratios), `sigma`, the shortest `wavelength` [km] that
        the maps resolve, NaN if there is none, the root mean square of the error over
        all points, `rmse` [m], and the global score of the 2023a challenge,
        `mu_rms` = 1 − RMS(ŷ − y) / RMS(y) over all points.
    """
    names = {"mu": "mu", "sigma": "sigma", "wavelength": "lambda_x"}
    error = report["sampled"].values - report["seen"].values
    known = np.isfinite(error)
    rmse = float(np.sqrt(np.mean(error[known] ** 2)))
    level = float(np.sqrt(np.mean(report["seen"].values[known] ** 2)))
    return {name: float(report[theirs]) for name, theirs in names.items()} | {
        "rmse": rmse,
        "mu_rms": 1.0 - rmse / level,
    }


def score_by_regime(
    maps: xr.DataArray,
    track: xr.Dataset,
    *,
    distance_km: xr.DataArray,
    variance: xr.DataArray,
) -> dict[str, float]:
    """The rows by regime of the 2023a global challenge: μ = 1 − var(ŷ − y) / var(y).

    A point where the map has no value counts in no score, so a map with holes is not
    held to them, and one with zeros there is.

    Args:
        maps: The sea level anomaly on `(time, lat, lon)` [m].
        track: The altimeter: `ssh`, here its anomaly [m], as for `score_along_track`.
        distance_km: The distance to the coast on `(lat, lon)` [km], NaN or 0 on land.
        variance: The variance of the anomaly over time on `(lat, lon)` [m²], which need
            not be the grid of the first.

    Returns:
        `<regime>.mu`, `.mu_rms`, `.rmse` [m] and `.count` for each regime of
        `xrops.mask.challenge_regimes` that has a point, and for `all`.
    """
    from xrops.mask import challenge_regimes
    from xrops.metrics import regime_scores

    places = ("lat", "lon")
    fields = [
        on_track(field, track, coords=places) for field in (distance_km, variance)
    ]
    found = regime_scores(
        on_track(maps, track), track["ssh"], challenge_regimes(*fields)
    )
    return {
        f"{regime}.{name}": float(found[name].sel(regime=regime))
        for regime in found["regime"].values
        if found["count"].sel(regime=regime) > 0
        for name in ("mu", "mu_rms", "rmse", "count")
    }
