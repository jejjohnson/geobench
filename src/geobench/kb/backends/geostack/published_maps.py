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
    from xrops.interpolate import along_track
    from xrops.metrics import along_track_scores

    sampled = along_track(maps, track)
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
        `mu` (the mean of daily ratios), `sigma`, the shortest `wavelength` [km] that
        the maps resolve, NaN if there is none, and the root mean square of the error
        over all points, `rmse` [m].
    """
    scores = along_track_report(maps, track, spectrum)
    names = {"mu": "mu", "sigma": "sigma", "wavelength": "lambda_x"}
    error = scores["sampled"].values - scores["seen"].values
    rmse = float(np.sqrt(np.nanmean(error**2)))
    return {name: float(scores[theirs]) for name, theirs in names.items()} | {
        "rmse": rmse
    }
