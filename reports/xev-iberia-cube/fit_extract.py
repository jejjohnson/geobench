"""The numbers of tutorial 23.1: yearly maxima, thresholds and peaks of every cell of a cube."""

import json

import numpy as np
import pandas as pd
import xarray as xr
from cube import HERE, by_squares, cell_at, cube, of_iberia, where
from network import told
from pyrox_xtreme.extraction import (
    decluster_separation,
    exceedance_counts,
    quantile_threshold,
    temporal_block_maxima,
)
from together import days as station_days
from together import stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def twice(maxima):
    """The share of the borders between two years where the maximum before and the one after are the same storm: (border, cell) and their mean."""
    when = maxima.time_of_max.values
    gap = np.diff(when, axis=0) / np.timedelta64(1, "D")
    return gap <= CONFIG["near"]


def by_blocks(maps, land):
    """For blocks of growing size, all of land: the mean over the blocks of the largest areal mean of a year, over the mean of the largest values of the cells themselves."""
    own = temporal_block_maxima(maps, "YS").values
    out = []
    for side in CONFIG["sides"]:
        mean, inside = by_squares(maps.values, land, side, CONFIG["land"])
        top = temporal_block_maxima(xr.DataArray(mean, coords={"time": maps.time}, dims=("time", "cell")), "YS").values
        around, _ = by_squares(own, land, side, CONFIG["land"])
        ratio = top.mean(0)[inside] / around.mean(0)[inside]
        out.append(dict(side=side, blocks=int(inside.sum()), ratio=told(ratio).tolist()))
    return out


def beside_stations(cells, places, kind):
    """How often a station and its cell have their highest day of the year on the same date, give or take a day."""
    spots = stations()
    when, x = station_days(kind)
    at = cell_at(places, spots.lat, spots.lon)
    seen = pd.DataFrame(x, when)
    ours = pd.DataFrame(cells.values[:, at], when)
    full = seen.notna().groupby(when.year).mean() >= CONFIG["whole"]
    gap = seen.fillna(-99).groupby(when.year).idxmax() - ours.groupby(when.year).idxmax()
    close = (gap.abs() <= pd.Timedelta(days=CONFIG["same"])).where(full)
    return dict(years=int(full.sum().sum()), same=float(np.nanmean(close.astype(float))))


if __name__ == "__main__":
    data = cube("highest", "rain", "morning", "window")
    land, places = data.iberia, where(data.iberia)
    rain, heat, window = (of_iberia(data[k], land) for k in ("morning", "highest", "window"))
    out = dict(cells=len(places), days=rain.sizes["time"])

    # 1. when does a day start?
    calendar = {k: temporal_block_maxima(of_iberia(data[k], land), "YS").values for k in ("rain", "morning", "window")}
    more = {k: calendar["window"].mean(0) / calendar[k].mean(0) for k in ("rain", "morning")}
    out["day"] = {k: told(v).tolist() for k, v in more.items()}

    # 2. a maximum for each cell and year, and where the year should start
    starts = {}
    for m in MONTHS:
        found = temporal_block_maxima(rain, f"YS-{m}", keep_time=True, min_periods=365)
        starts[m] = twice(found.dropna("time", how="all"))
    out["twice"] = {m: float(v.mean()) for m, v in starts.items()}
    wettest = temporal_block_maxima(rain, "YS", keep_time=True)
    hottest = temporal_block_maxima(heat, "YS", keep_time=True)
    month = pd.DatetimeIndex(wettest.time_of_max.values.ravel()).month.values.reshape(wettest.shape)
    season = np.stack([(month == m).mean(0) for m in range(1, 13)], 1)  # (cell, month)

    # 3. a threshold for each cell
    wet = rain.where(rain >= CONFIG["wet"])
    lines = {
        "height": xr.full_like(rain[0], CONFIG["height"], dtype=float).drop_vars("time"),
        "all": quantile_threshold(rain, CONFIG["share"], dim="time"),
        "wet": quantile_threshold(wet, CONFIG["wet_share"], dim="time"),
    }
    counts = {k: exceedance_counts(rain, v, "YS") for k, v in lines.items()}
    # 4. from days to events
    # xarray can't label a stacked cell in the result, so the cells are numbered
    plain = xr.DataArray(rain.values, coords={"time": rain.time}, dims=("time", "cell"))
    line = xr.DataArray(lines["all"].values, dims="cell")
    peaks = decluster_separation(plain, line, CONFIG["separation"]).reindex(time=rain.time)
    events = peaks.notnull().groupby("time.year").sum().values  # (year, cell)
    over = counts["all"].values
    out["threshold"] = {k: dict(line=told(v.values).tolist(), days=told(counts[k].values.mean(0)).tolist()) for k, v in lines.items()}
    spread = lambda n: n.var(0, ddof=1) / n.mean(0)
    out["events"] = dict(
        days=float(over.mean()),
        events=told(events.mean(0)).tolist(),
        total=int(events.sum()),
        spread=dict(days=told(spread(over)).tolist(), events=told(spread(events)).tolist()),
    )
    # 5. first the mean, or first the maximum?
    out["blocks"] = by_blocks(data.morning, land)
    mean = rain.mean("cell")
    region = temporal_block_maxima(mean, "YS", keep_time=True)
    out["region"] = dict(of_mean=float(region.mean()), of_maxima=float(wettest.mean()), top=float(region.max()), when=str(region.time_of_max.values[int(region.argmax())])[:10])
    # does the cube know the days?
    out["stations"] = dict(rain=beside_stations(rain, places, "rain"), heat=beside_stations(heat, places, "heat"))
    out["record"] = {
        k: dict(value=float(v.max()), place=places.iloc[int(v.max("time").argmax())].tolist(), day=str(v.time.values[int(v.max("cell").argmax())])[:10]) for k, v in (("rain", rain), ("heat", heat), ("window", window))
    }

    at = {k: int(cell_at(places, *v)[0]) for k, v in CONFIG["places"].items()}
    np.savez_compressed(
        HERE / "fits/extract.npz",
        latitude=places.latitude, longitude=places.longitude,
        height=of_iberia(data.height, land).values,
        rain=wettest.values, rain_day=wettest.time_of_max.values.astype("datetime64[D]"),
        heat=hottest.values,
        season=season,
        **{f"more_{k}": v for k, v in more.items()},
        **{f"line_{k}": v.values for k, v in lines.items() if k != "height"},
        **{f"days_{k}": v.values.mean(0) for k, v in counts.items()},
        events=events.mean(0),
        **{f"rain_at_{i}": rain.values[:, c] for i, c in enumerate(at.values())},
        **{f"heat_at_{i}": heat.values[:, c] for i, c in enumerate(at.values())},
        **{f"peak_at_{i}": np.flatnonzero(peaks.notnull().values[:, c]) for i, c in enumerate(at.values())},
    )
    out["places"] = {k: dict(cell=c, line=float(lines["all"].values[c]), events=float(events[:, c].mean())) for k, c in at.items()}
    (HERE / "fits/extract.json").write_text(json.dumps(out))
    print(json.dumps(out, indent=1))
