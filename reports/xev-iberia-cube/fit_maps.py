"""The numbers of tutorial 23.3: the 100-year wettest day of every cell, what it's worth over a region, and how it stands next to the gauges."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from beside import at_points, gauge_years, tops
from cube import HERE, YEARS, by_squares, cell_at, cube
from cube import where as cells_of
from every import draw, table
from fit_every import believed, by_year, listening
from network import ALONE, apart, law, level, told
from pyrox_xtreme.primitives import gev_log_prob
from scipy.stats import spearmanr
from together import redraw

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELDS = HERE.parent / "xev-spatial-fields"


def loss(v, y, w):
    """Minus the log posterior of a cell when year n counts w_n times."""
    each = gev_log_prob(y, *law(v))
    return 0.5 * (((v - ALONE.centre) / ALONE.spread) ** 2).sum() - (w * jnp.where(w > 0, each, 0.0)).sum()


@jax.jit
def again(y, start, w):
    """The best numbers of every cell for sets of years that are drawn again: (set, cell, 3), from the fits to the record itself."""
    grad, bend = jax.grad(loss), jax.hessian(loss)
    cuts = jnp.append(0.5 ** jnp.arange(CONFIG["halvings"]), 0.0)

    def one(y, v, w):
        def step(_, v):
            size, turn = jnp.linalg.eigh(bend(v, y, w))
            go = turn @ (turn.T @ grad(v, y, w) / jnp.maximum(jnp.abs(size), CONFIG["least_curvature"]))
            tried = v - cuts[:, None] * go
            found = jax.vmap(loss, (0, None, None))(tried, y, w)
            return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]

        return jax.lax.fori_loop(0, CONFIG["steps"], step, v)

    return jax.vmap(jax.vmap(one, (0, 0, None)), (None, None, 0))(y, start, w)


def shuffled(draws, like):
    """The draws of each cell in another order: that of `like`, so that a set of years that was wet in one cell stays with the same set in the others. Both are (draw, cell)."""
    if draws.shape != like.shape:
        raise ValueError("as many sets of years as draws are needed: every.draws and fit_maps.redrawn")
    order = like.argsort(0).argsort(0)
    return np.take_along_axis(np.sort(draws, 0), order, 0)


def by_regions(land, ways):
    """The range of the mean level over square regions of growing size, and over all of the land: high end over low end, the region in the middle."""
    out = []
    for side in CONFIG["sides"]:
        row = dict(side=side)
        for name, draws in ways.items():
            whole = np.zeros((len(draws), *land.shape))
            whole[:, land.values] = draws
            means, inside = by_squares(whole, land, side, CONFIG["land"])
            ends = told(means[:, inside])
            row |= {"regions": int(inside.sum()), name: float(np.median(ends[:, 2] / ends[:, 1]))}
        out.append(row)
    row = dict(side=0, regions=1)
    for name, draws in ways.items():
        row[name] = told(draws.mean(1)).tolist()
    return [*out, row]


def by_decades(gauge, cell, ratio):
    """What the cell has of the station's yearly maximum, or how far it's from it, period by period. Each station is first held against its own mean over all years, so that stations that come and go do no harm. Whole years are drawn again; None for a period without stations."""
    period = np.digitize(YEARS, CONFIG["dials"])
    there = np.isfinite(gauge)
    a, b = (np.where(there, v, 0) for v in (gauge, cell))
    if ratio:
        usual = a * (b.sum(1) / a.sum(1))[:, None]
        how = lambda w: (b @ w).sum(0) / (usual @ w).sum(0) * b.sum() / a.sum()
    else:
        usual = there * ((b - a).sum(1) / there.sum(1))[:, None]
        how = lambda w: ((b - a - usual) @ w).sum(0) / (there @ w).sum(0) + (b - a).sum() / there.sum()
    votes, out = redraw(CONFIG["seed"], CONFIG["redrawn"]), []
    for k in range(len(CONFIG["dials"]) + 1):
        now = np.where((period == k) & there.any(0), 1.0, 0.0)
        w = (votes * now).T
        found = how(w[:, w.sum(0) > 0]) if now.any() else None
        out.append(None if found is None else [float(how(now[:, None])[0]), *told(found)[1:].tolist()])
    return out


if __name__ == "__main__":
    kept = np.load(HERE / "fits/extract.npz")
    y = kept["rain"].T.astype(float)  # (cell, year), mm
    land = cube("height").iberia
    out = {}

    # 1. each cell by itself, with the shape of its neighbourhood
    fits = table(y)
    years = np.asarray(by_year(jnp.asarray(fits.peak), jnp.asarray(y)))
    w, _ = believed(fits, years, listening(apart(kept["latitude"], kept["longitude"]), CONFIG["length"]))
    v = draw(fits, w, CONFIG["seed"])
    levels = level(v, CONFIG["period"])  # (draw, cell)
    curves = np.stack([told(level(v, T)) for T in CONFIG["periods"]], 1)
    at = told(levels)
    out["map"] = dict(lowest=float(at[:, 0].min()), highest=float(at[:, 0].max()), wide=told(at[:, 2] / at[:, 1]).tolist(), above=float((y > at[:, :1]).mean()))

    # 2. all cells together: years drawn again say which cells go up and down with each other
    votes = redraw(CONFIG["seed"], CONFIG["redrawn"])
    start = v.mean(0)
    parts = [np.asarray(again(jnp.asarray(y), jnp.asarray(start), jnp.asarray(votes[i : i + CONFIG["block"]]))) for i in range(0, len(votes), CONFIG["block"])]
    moved = np.concatenate(parts)
    like = level(moved, CONFIG["period"])
    if not np.isfinite(like).all():
        raise ValueError("a set of years has no fit")
    joint = shuffled(levels, like)
    out["regions"] = by_regions(land, dict(alone=levels, together=joint, years=like))
    out["top"] = told(joint.max(1)).tolist()

    # 3. next to the gauges
    first, tall, new, more = gauge_years()
    where, tall = pd.concat([first, new]), np.concatenate([tall, more])  # (gauge, year)
    # the map above, and the same at the points in the sea, so that it can be read between the cells at the coast
    box = tops()
    points = box.stack(cell=("latitude", "longitude"))
    away = apart(np.r_[points.latitude, kept["latitude"]], np.r_[points.longitude, kept["longitude"]])[: points.shape[1], points.shape[1] :]
    around, _ = believed(fits, years, listening(away, CONFIG["length"]))
    said = draw(table(points.values.T.astype(float)), around, CONFIG["seed"])
    ours_at, inside = away.argmin(0), np.arange(away.shape[1])
    line = {}
    for T in CONFIG["passed"]:
        here = told(level(said, T))[:, 0]
        here[ours_at] = curves[inside, CONFIG["periods"].index(T), 0]
        line[T] = box[0].copy(data=here.reshape(box.shape[1:]))
    out["gauges"] = dict(gauges=len(where), years=int(np.isfinite(tall).sum()), passed={}, count={})
    for T in CONFIG["passed"]:
        above = tall > at_points(line[T], where.lat, where.lon)[:, None]
        out["gauges"]["count"][T], out["gauges"]["passed"][T] = int(above.sum()), float(above.sum() / np.isfinite(tall).sum())
    spots = np.genfromtxt(FIELDS / "data/iberia_cells.csv", delimiter=",", names=True)
    theirs = np.load(FIELDS / "fits/levels.npz")["smooth"][:, 0]
    ours = at_points(line[CONFIG["period"]], spots["lat"], spots["lon"])
    out["beside"] = dict(ratio=told(ours / theirs).tolist(), rank=float(spearmanr(ours, theirs).statistic), tops=[float(ours.max()), float(theirs.max())])

    # 4. the hottest day, at the stations with heat
    spots_heat = pd.read_csv(FIELDS / "data/heat.csv", index_col="station_id")
    warm = pd.read_csv(FIELDS / "data/heat_years.csv", index_col=["station_id", "year"]).top.unstack("year").reindex(spots_heat.index, columns=YEARS).to_numpy()
    places = cells_of(land)
    nearest = cell_at(places, spots_heat.lat, spots_heat.lon)
    hottest = kept["heat"].T[nearest]
    less = np.nanmean(np.where(np.isfinite(warm), hottest - warm, np.nan), 1)
    higher = (kept["height"][nearest] - spots_heat.altitude.to_numpy()) / 1000  # km
    slope, rest = np.polyfit(higher, less, 1)
    out["heat"] = dict(stations=len(less), years=int(np.isfinite(warm).sum()), less=told(less).tolist(), slope=float(slope), rest=float(rest), left=told(less - slope * higher).tolist(), worst=float(less.min()))

    # 5. does the cell stay as far below the station through the decades?
    long = np.isfinite(tall[: len(first)]).sum(1) >= CONFIG["long"]
    rain_cells = at_points(box, where.lat, where.lon).T
    pick = np.flatnonzero(long)
    out["rain_drift"] = dict(stations=len(pick), periods=by_decades(tall[pick], rain_cells[pick], True))
    old = np.isfinite(warm).sum(1) >= CONFIG["long"]
    out["heat_drift"] = dict(stations=int(old.sum()), periods=by_decades(warm[old], hottest[old], False))

    np.savez_compressed(
        HERE / "fits/maps.npz", curves=curves,
        ours=ours, theirs=theirs, lat=spots["lat"], lon=spots["lon"],
    )
    (HERE / "fits/maps.json").write_text(json.dumps(out))
    print(json.dumps(out, indent=1))
