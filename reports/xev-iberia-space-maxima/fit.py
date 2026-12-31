"""What 76 years of maps say with blocks of cells and with windows of days. Writes `fits/fit.json` and `fits/maxima.npz`."""

import json

import numpy as np
import pandas as pd
from iberia import (
    CONFIG as SHARED,
    ENDS,
    HERE,
    around,
    load,
    rarity,
    same_law,
    says,
    thermometer,
    votes_of_windows,
    worth,
)
from pyrox_xtreme.extraction import (
    sliding_block_maxima,
    spatial_block_maxima,
    temporal_block_maxima,
)
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def by_size(yearly):
    """The hottest day anywhere in a block round each place, as the block grows."""
    out = {}
    for place in CONFIG["places"]:
        out[place] = []
        for side in CONFIG["sides"]:
            block = around(yearly, place, side)
            out[place].append(
                dict(
                    says(block.max(1)),
                    cells=block.shape[1],
                    worth=worth(block),
                    seen=float(np.median(block.max(1))),
                )
            )
    return out


def by_border(yearly):
    """The typical year of the block that a place falls in, for every way to lay the borders."""
    side, out = SHARED["side"], {}
    for place, middle in CONFIG["places"].items():
        row, column = (
            int(np.abs(yearly[k].values - v).argmin())
            for k, v in zip(("latitude", "longitude"), middle, strict=True)
        )
        found = []
        for south in range(max(0, row - side + 1), row + 1):
            for west in range(max(0, column - side + 1), column + 1):
                block = yearly[:, south : south + side, west : west + side]
                sizes = {"latitude": block.shape[1], "longitude": block.shape[2]}
                tops = spatial_block_maxima(block, sizes)
                found.append(float(tops.median()))
        out[place] = [min(found), max(found)]
    return out


def by_worth(yearly):
    """θ of the blocks of each size that are all land: the mean, the lowest and the highest."""
    out = {}
    for side in CONFIG["sides"]:
        found = []
        for i in range(yearly.shape[1] - side + 1):
            for j in range(yearly.shape[2] - side + 1):
                block = yearly.values[:, i : i + side, j : j + side].reshape(
                    len(yearly), -1
                )
                block = block[:, np.isfinite(block[0])]
                if block.shape[1] >= CONFIG["land"] * side**2:
                    found.append(worth(block))
        out[str(side)] = [
            len(found),
            *map(float, (np.mean(found), min(found), max(found))),
        ]
    return out


def somewhere(flat, block, laws, block_laws, rng):
    """How often some cell passes its own level, against the period of that level."""
    out, draws = {}, rng.integers(len(flat), size=(CONFIG["again"], len(flat)))
    for name, y, p in (("iberia", flat, laws), ("block", block, block_laws)):
        out[name] = {}
        for period in CONFIG["periods"]:
            above = y > genextreme.isf(1 / period, *p.T)
            years = above.any(1)
            places = np.log1p(-years.mean()) / np.log1p(-1 / period)
            again = np.quantile(years[draws].mean(1), ENDS[1:])
            out[name][str(period)] = dict(
                share=float(years.mean()),
                ends=again.tolist(),
                cells=float(above.mean()),
                places=float(places),
            )
    return out


def laws_of(y):
    """The GEV of each cell by maximum likelihood, in SciPy's order: (cell, −ξ, μ, σ)."""
    return np.array([genextreme.fit(v, 0.2, loc=v.mean(), scale=v.std()) for v in y.T])


if __name__ == "__main__":
    days, rng = load(), np.random.default_rng(CONFIG["seed"])
    place, side = SHARED["place"], SHARED["side"]
    yearly = temporal_block_maxima(days, "YS")
    years, land = yearly.time.dt.year.values, np.isfinite(yearly.values[0])
    flat = yearly.values[:, land].astype(float)
    lat, lon = (
        g[land] for g in np.meshgrid(yearly.latitude, yearly.longitude, indexing="ij")
    )
    out = dict(
        first=int(years[0]), last=int(years[-1]), days=len(days), cells=flat.shape[1]
    )

    # the hottest place of each year, and that it does not matter if space or time comes first
    everywhere = days.max(("latitude", "longitude"))
    if not np.allclose(temporal_block_maxima(everywhere, "YS"), flat.max(1)):
        raise ValueError("the largest of the largest has to be the same both ways")
    where, many = np.unique(flat.argmax(1), return_counts=True)
    order = np.argsort(-many, kind="stable")
    out["hottest"] = [
        [float(lat[c]), float(lon[c]), int(n)]
        for c, n in zip(where[order], many[order], strict=True)
    ]
    out["whole"] = dict(says(flat.max(1)), worth=worth(flat))

    out["sizes"], out["borders"], out["worth"] = (
        by_size(yearly),
        by_border(yearly),
        by_worth(yearly),
    )
    t = years - years.mean()
    slopes = t @ flat / (t @ t)
    out["trend"] = dict(
        slope=[float(q) for q in np.quantile(10 * slopes, [0.5, 0.05, 0.95])],
        worth=worth(flat - t[:, None] * slopes),
    )
    out["at_most"] = worth(
        rng.random(flat.shape)
    )  # what 76 years can tell of so many independent cells

    block, own = around(yearly, place, side), around(yearly, place, 1)[:, 0]
    laws, block_laws = laws_of(flat), laws_of(block)
    out["somewhere"] = somewhere(flat, block, laws, block_laws, rng)

    # neighbours as more years, each with a vote
    tops, theta = same_law(block, own), worth(block)
    share = np.repeat(1 / block.shape[1], tops.size)
    out["pooled"] = dict(
        cells=block.shape[1],
        worth=theta,
        spreads=[float(block.std(0).min()), float(block.std(0).max())],
        one=says(own),
        all=says(tops.ravel()),
        places=says(tops.ravel(), theta * share),
        once=says(tops.ravel(), share),
    )

    # windows of days, at one cell
    here = days.sel(
        dict(zip(("latitude", "longitude"), CONFIG["places"][place], strict=True))
    )
    window = CONFIG["window"]
    slid = sliding_block_maxima(here, window, keep_time=True).dropna("time")
    values, counts = votes_of_windows(here.values.astype(float), window)
    if counts.sum() != slid.size or not np.allclose(np.unique(slid), values):
        raise ValueError("the two ways to slide a window have to agree")
    out["windows"] = dict(
        many=int(slid.size),
        days=len(np.unique(slid.time_of_max)),
        values=len(values),
        all=says(values, counts),
        once=says(values, counts / window),
        most=int(np.unique(slid.time_of_max, return_counts=True)[1].max()),
    )

    # a cell against the thermometer in it
    station = thermometer()
    station = station[
        (station.index.year >= years[0]) & (station.index.year <= years[-1])
    ]
    station = station.groupby(station.index.year).max()
    both = pd.Series(own, years).reindex(station.index)
    out["thermometer"] = dict(
        years=len(station),
        higher=float((station - both).mean()),
        level=says(station.values)["level"],
        cell=says(both.values)["level"],
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/maxima.npz",
        maxima=flat,
        latitude=lat,
        longitude=lon,
        laws=laws,
        rarity=rarity(flat),
        everywhere=everywhere.values,
        here=here.values,
    )
