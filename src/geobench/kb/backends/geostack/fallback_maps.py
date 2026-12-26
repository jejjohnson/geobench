"""Where a sea level map falls back to no anomaly: under ice, far from tracks, and where
it does worse than zero on a satellite that was left out.

A map x̂ becomes α m x̂. The mask m goes from 0 to 1 over a distance, since a step in the
sea level is a false current, and α is one number per class of ocean, fitted on a
satellite that neither made the maps nor scores them. Zero is zero anomaly: the full sea
level there is the mean topography.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping

import numpy as np
import xarray as xr
from jaxtyping import Float

from geobench.kb.backends.geostack.patch_maps import (
    DIMS,
    distance_from,
    on_cells,
    ramp,
)


def ice_share(field: xr.DataArray) -> xr.DataArray:
    """The concentration of ice as a share, 0 to 1, whatever its file counts in.

    Args:
        field: `ice_conc`, whose `units` say whether it is in percent.

    Raises:
        ValueError: If a field that does not say so has values above one.
    """
    if field.attrs.get("units", "1").strip() in ("%", "percent"):
        return 0.01 * field
    if float(field.max()) > 1.0:
        raise ValueError("ice_conc is above 1, and its units do not say percent")
    return field


def away_from_ice(
    ice: xr.DataArray,
    days: np.ndarray,
    lat: Float[np.ndarray, " y"],
    lon: Float[np.ndarray, " x"],
    *,
    above: float,
    over_km: float,
    within_days: float,
) -> xr.DataArray:
    """m of the ice: zero under it, and one from some distance on.

        m(s, t) = min(1, d(s, t) / D),   d = the distance to the nearest ice

    Args:
        ice: The share of a cell under ice, on `(time, lat, lon)`, NaN where it is not
            known, such as on land, which counts as no ice.
        days: The days of the maps.
        lat: The latitudes of the maps.
        lon: Their longitudes.
        above: The share from which on a cell is under ice.
        over_km: D.
        within_days: How far in time from its map a field of ice may be.

    Returns:
        m on `(time, lat, lon)`.

    Raises:
        ValueError: If a day has no field of ice near enough.
    """
    nearest = ice["time"].sel(time=days, method="nearest").values
    late = np.abs(nearest - days) > np.timedelta64(int(within_days * 86400), "s")
    if late.any():
        raise ValueError(
            f"no ice within {within_days} days of {np.asarray(days)[late][0]}"
        )
    masks = {
        day: ramp(
            distance_from(on_cells(ice.sel(time=day), lat, lon) >= above), over_km
        ).values
        for day in np.unique(nearest)
    }
    return _daily((masks[day] for day in nearest), days, lat, lon)


def near_tracks(
    passes: xr.Dataset,
    days: np.ndarray,
    lat: Float[np.ndarray, " y"],
    lon: Float[np.ndarray, " x"],
    *,
    km: float,
    over_km: float,
    within_days: float,
    lead: np.timedelta64 | None = None,
) -> xr.DataArray:
    """m of the tracks: one near them, and zero far from every one.

        m(s, t) = min(1, max(0, (L − d(s, t)) / D)),   d = the distance to the nearest

    A cell counts as crossed when a point of a pass lies nearer to it than to others.

    Args:
        passes: The points that made the maps, over `points` with `time`, `lat`, `lon`.
        days: The days of the maps.
        lat: The latitudes of the maps, evenly spaced.
        lon: Their longitudes.
        km: L, from where on the map is zero.
        over_km: D, the distance over which it fades before.
        within_days: How far in time from its map a point may be.
        lead: How long before its map the last point may be, for a task that is no
            reanalysis. `None` takes the points after a map too.

    Returns:
        m on `(time, lat, lon)`.
    """
    # --- the cell of each point ---
    steps = [float(axis[1] - axis[0]) for axis in (lat, lon)]
    row = np.round((passes["lat"].values - lat[0]) / steps[0]).astype(int)
    east = (passes["lon"].values - lon[0] + 0.5 * steps[1]) % 360.0
    column = np.floor(east / steps[1]).astype(int)
    held = (row >= 0) & (row < lat.size) & (column < lon.size)
    row, column, time = row[held], column[held], passes["time"].values[held]

    def of_a_day(day: np.datetime64) -> np.ndarray:
        since = (time - day) / np.timedelta64(1, "D")
        near = np.abs(since) <= within_days
        if lead is not None:
            near &= time <= day - lead
        crossed = np.zeros((lat.size, lon.size), bool)
        crossed[row[near], column[near]] = True
        places = xr.DataArray(crossed, {"lat": lat, "lon": lon}, ("lat", "lon"))
        return ramp(km - distance_from(places), over_km).values

    return _daily((of_a_day(day) for day in days), days, lat, lon)


def _daily(masks: Iterable[np.ndarray], days, lat, lon) -> xr.DataArray:
    return xr.DataArray(
        np.stack(list(masks)), {"time": days, "lat": lat, "lon": lon}, DIMS
    )


# --- the shrink of a class ----------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Shrink:
    """The factor of a class, and how well a satellite tells it.

    Attributes:
        factor: α, 0 to 1.
        spread: The standard deviation of α over redrawn blocks of days, NaN with fewer
            than two blocks.
        points: The points it was fitted on.
        blocks: The blocks of days that have some.
    """

    factor: float
    spread: float
    points: int
    blocks: int

    def told(self, spreads: float) -> float:
        """α where it stands out from its spread by some times, and 0 elsewhere.

        A value of 0.2 ± 0.3 says nothing against zero, nor does one of a single block,
        whose spread is not known.

        Examples:
            >>> Shrink(0.2, 0.3, 100, 8).told(1.0), Shrink(0.8, 0.1, 100, 8).told(1.0)
            (0.0, 0.8)
        """
        return self.factor if self.factor > spreads * self.spread else 0.0


def _factor(
    sums: Float[np.ndarray, "*draw 5"],
) -> Float[np.ndarray, "*draw"]:
    # α = min(1, max(0, ⟨x̂ y⟩ / ⟨x̂²⟩)) of anomalies, from N, Σx, Σy, Σx², Σxy
    count, x, y, xx, xy = np.moveaxis(sums, -1, 0)
    together, alone = count * xy - x * y, count * xx - x**2
    # a map that does not change in a class has nothing to shrink
    varies = alone > 1e-12 * count * xx
    ratio = np.divide(together, alone, out=np.zeros_like(alone), where=varies)
    return np.clip(ratio, 0.0, 1.0)


def fit_shrink(
    mapped: Float[np.ndarray, " point"],
    seen: Float[np.ndarray, " point"],
    time: np.ndarray,
    *,
    block_days: float,
    draws: int,
    seed: int,
) -> Shrink:
    """The factor by which a map fits a satellite left out best.

        α = min(1, max(0, ⟨x̂ y⟩ / ⟨x̂²⟩)),   both less their means

    The variance of α x̂ − y is a parabola in α, so the clipped minimum is no worse than
    the map (α = 1) nor than zero (α = 0) on these points.

    Args:
        mapped: x̂, the map at the points of the satellite [m]. A point where it or the
            satellite is NaN does not count.
        seen: y, the anomaly that the satellite saw [m].
        time: When.
        block_days: The days of a block, such as 7. Whole blocks are redrawn, since
            neighbouring points err alike.
        draws: How often the blocks are redrawn for the spread.
        seed: The seed of the draws.

    Returns:
        The factor and its spread.

    Raises:
        ValueError: If no point counts.

    Examples:
        >>> level = np.array([1.0, -1.0, 2.0, -2.0])
        >>> days = np.datetime64("2020-01-01") + np.arange(4)
        >>> fit = fit_shrink(2 * level, level, days, block_days=2, draws=9, seed=0)
        >>> fit.factor, fit.spread
        (0.5, 0.0)
    """
    known = np.isfinite(mapped) & np.isfinite(seen)
    if not known.any():
        raise ValueError("no point of the satellite lies on the maps")
    x, y, when = mapped[known], seen[known], time[known]
    # off their means, so that the sums lose no digits
    x, y = x - x.mean(), y - y.mean()
    since = (when - when.min()) / np.timedelta64(1, "D")
    _, block = np.unique(np.floor(since / block_days), return_inverse=True)
    columns = (np.ones(x.size), x, y, x * x, x * y)
    sums = np.stack([np.bincount(block, weights=each) for each in columns], axis=-1)
    blocks = len(sums)
    spread = np.nan
    if blocks > 1:
        rng = np.random.default_rng(seed)
        times = rng.multinomial(blocks, np.full(blocks, 1.0 / blocks), size=draws)
        spread = float(_factor(times @ sums).std())
    return Shrink(float(_factor(sums.sum(axis=0))), spread, int(x.size), blocks)


#: The names that one satellite has in the files, one for each orbit it was moved to.
_ORBITS = (
    ("al", "alg"),
    ("c2", "c2n"),
    ("e1", "e1g"),
    ("en", "enn"),
    ("h2", "h2a", "h2ag", "h2g"),
    ("j1", "j1n", "j1g"),
    ("j2", "j2n", "j2g"),
    ("j3", "j3n", "j3g"),
    ("tp", "tpn"),
)
_SATELLITES = {name: names[0] for names in _ORBITS for name in names}


def refuse_judge(mission: str, *, judge: str, mapped: Iterable[str]) -> None:
    """Refuse to fit a shrink on a satellite that scores the maps, or that made them.

    A satellite keeps its errors when it changes orbit, so `c2` and `c2n` are the same.

    Args:
        mission: The satellite of the fit.
        judge: The one that scores the experiment.
        mapped: Those that the maps are made from.

    Raises:
        ValueError: If it is one of them.
    """
    satellite = _SATELLITES.get(mission, mission)
    if satellite == _SATELLITES.get(judge, judge):
        raise ValueError(
            f"{mission} scores this experiment: a shrink fitted on it scores itself"
        )
    if satellite in {_SATELLITES.get(each, each) for each in mapped}:
        raise ValueError(f"{mission} made the maps: fit the shrink on one left out")


def shrunk(shares: xr.DataArray, factors: Mapping[str, float]) -> xr.DataArray:
    """α(s) = Σ_c share_c(s) α_c, which goes from class to class without a step.

    Args:
        shares: The share of each class, over `(class, lat, lon)`.
        factors: α of each class.

    Raises:
        ValueError: If a class has no factor.
    """
    names = [str(name) for name in shares["class"].values]
    if missing := [name for name in names if name not in factors]:
        raise ValueError(f"shrink has no factor for {', '.join(missing)}")
    alpha = xr.DataArray(
        [float(factors[name]) for name in names], {"class": names}, ("class",)
    )
    return (shares * alpha).sum("class")
