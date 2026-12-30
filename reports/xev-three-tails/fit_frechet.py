"""Tutorial 4.3: what a power tail does to records and averages, two ways to its shape, and how much an opinion about the shape is worth. Writes `fits/frechet.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from laws import CONFIG as SHARED
from laws import ENDS, HERE, NAMES, best, level, log_density, on_grid, seville, three
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_icdf, gev_survival

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RAIN = HERE.parent / "xev-valencia-wettest-day/data"
T = SHARED["period"]


def days():
    """The rain of each day in València, mm, from NOAA."""
    table = pd.read_csv(RAIN / "noaa.csv", index_col="day", parse_dates=True)
    return table.rain[(table.index.year >= CONFIG["first"]) & (table.index.year <= CONFIG["last"])]


def valencia():
    """The wettest day of each year, mm: AEMET's months, and NOAA's days for a month that AEMET leaves out."""
    months = pd.read_csv(RAIN / "station.csv", index_col="month")
    months.index = pd.to_datetime(months.index)
    months = months.wettest[(months.index.year >= CONFIG["first"]) & (months.index.year <= CONFIG["last"])]
    rain = days()
    months = months.fillna(rain.groupby(rain.index.to_period("M").to_timestamp()).max())
    series = xr.DataArray(months.to_numpy(float), coords={"time": months.index.to_numpy()}, dims="time")
    return temporal_block_maxima(series, "YS", min_periods=12).to_numpy()


def opinions(shape, w):
    """Three posteriors from one: as it is, with the negative shapes cut off, and with the shapes of the world as a prior."""
    world, wide = CONFIG["world"], CONFIG["prior"]["shape"]
    swap = np.exp(-0.5 * ((shape - world["centre"]) / world["reach"]) ** 2 + 0.5 * (shape / wide) ** 2)
    return dict(gev=w, frechet=w * (shape > 0) / w[shape > 0].sum(), world=w * swap / (w @ swap))


def said(cells, w):
    out = {k: three(c, w) for k, c in zip(NAMES, cells, strict=True)}
    return dict(out, level=three(level(T, *cells), w))


def broken(cells, w, old):
    """If a year passes the old record, how high is the new one? The amounts that it stays below with some chances."""
    v = np.linspace(old, 6 * old, 400)
    keep = w > 1e-9
    law = [jnp.asarray(c[keep]) for c in cells]
    left = np.array([w[keep] @ np.asarray(gev_survival(u, *law)) for u in v])
    return [float(np.interp(1 - p, (left / left[0])[::-1], v[::-1])) for p in CONFIG["broken"]]


def moment_shares(law, k):
    """How much of the average of yᵏ comes from years rarer than once in T, by adding it up over the rate t = −log F; and nothing when the average is infinite."""
    if k * law[2] >= 1:
        return None
    s = np.linspace(-60 / (1 - k * law[2]), np.log(30), 400001)
    t = np.exp(s)
    y = np.maximum(law[0] + law[1] * np.expm1(-law[2] * s) / law[2], 0)
    part = np.exp(k * np.log(np.maximum(y, 1e-300)) + s - t)
    return [float(part[s < np.log(-np.log1p(-1 / T))].sum() / part.sum()) for T in CONFIG["shares"]]


def running(rng):
    """The mean and the standard deviation of longer and longer made-up records, in units of the scale."""
    asked, out = CONFIG["running"], {}
    at = np.unique(np.geomspace(5, asked["years"], asked["points"]).round().astype(int))
    u = rng.uniform(size=(asked["records"], asked["years"]))
    count = np.arange(1, asked["years"] + 1)
    for shape in asked["shapes"]:
        y = np.asarray(gev_icdf(jnp.asarray(u), 0.0, 1.0, shape))
        mean = y.cumsum(1) / count
        sd = np.sqrt(np.maximum((y**2).cumsum(1) / count - mean**2, 0))
        out[str(shape)] = dict(mean=mean[:, at - 1].tolist(), sd=sd[:, at - 1].tolist())
    return dict(at=at.tolist(), shapes=out)


def hill(values):
    """Hill's estimate of the shape from the k largest values, for each k."""
    top = np.log(np.sort(values)[::-1])
    asked = CONFIG["hill"]
    ks = np.unique(np.geomspace(asked["from"], min(asked["to"], len(top) - 1), asked["points"]).round().astype(int))
    return dict(k=ks.tolist(), shape=[float(top[:k].mean() - top[k]) for k in ks])


def judge(rng):
    """The level from made-up records of rain, under four opinions about the shape."""
    asked, world, out = CONFIG["judge"], CONFIG["world"], {}
    grid = on_grid(asked["grid"], CONFIG["prior"])
    cells = [grid.cells[k] for k in NAMES]
    levels, shape = level(T, *cells), cells[2]
    order = np.argsort(levels)
    fast, prior = [jnp.asarray(c, "f4") for c in cells], jnp.asarray(grid.prior, "f4")
    # each opinion as a factor on the posterior of the GEV
    factors = dict({k: v / v.max() for k, v in opinions(shape, np.ones(len(shape))).items()}, gumbel=1.0 * (abs(shape) < 1e-9))
    names, factors = list(factors), jnp.asarray(np.array([f[order] for f in factors.values()]), "f4")
    ordered = jnp.asarray(levels[order], "f4")

    @jax.jit
    def ask(y):
        total = jax.lax.scan(lambda t, v: (t + log_density(v, *fast), None), prior, y)[0]
        w = jax.nn.softmax(total)[order] * factors
        share = jnp.cumsum(w, 1) / w.sum(1, keepdims=True)
        return jax.vmap(lambda s: jnp.interp(jnp.array(ENDS), s, ordered))(share)

    for name, one in asked["shapes"].items():
        rows = []
        for n in asked["lengths"]:
            shapes = np.full(asked["records"], one) if one else rng.normal(world["centre"], world["reach"], asked["records"])
            truth = level(T, asked["location"], asked["scale"], shapes)
            u = jnp.asarray(rng.uniform(size=(asked["records"], n)))
            y = np.asarray(gev_icdf(u, asked["location"], asked["scale"], shapes[:, None]), "f4")
            said = np.array([ask(row) for row in y])
            off = said[:, :, 0] / truth[:, None] - 1
            inside = (said[:, :, 1] <= truth[:, None]) & (truth[:, None] <= said[:, :, 2])
            rows.append(
                dict(
                    years=n,
                    **{k: dict(error=float(np.sqrt((off[:, i] ** 2).mean())), bias=float(off[:, i].mean()), inside=float(inside[:, i].mean())) for i, k in enumerate(names)},
                )
            )
        out[name] = rows
    return out


if __name__ == "__main__":
    y, rng = valencia(), np.random.default_rng(CONFIG["seed"])
    grid = on_grid(CONFIG["grid"], CONFIG["prior"])
    cells = [grid.cells[k] for k in NAMES]
    w = grid.weights(sum(grid.each(v) for v in y))
    out = dict(first=CONFIG["first"], maxima=y.tolist(), mle=best(y))
    every = opinions(cells[2], w)
    out["opinions"] = {k: said(cells, v) for k, v in every.items()}
    shapes = np.unique(cells[2])
    out["shapes"] = dict(at=shapes.tolist(), **{k: np.bincount(np.searchsorted(shapes, cells[2]), v).tolist() for k, v in every.items()})
    line = on_grid(CONFIG["line"], CONFIG["prior"])
    straight = [line.cells[k] for k in NAMES]
    v = line.weights(sum(line.each(u) for u in y))
    out["opinions"]["gumbel"] = said(straight, v)
    out["broken"] = dict(old=float(y.max()), gev=broken(cells, w, y.max()), gumbel=broken(straight, v, y.max()))

    out["infinite"] = {str(k): float(w[cells[2] >= 1 / k].sum()) for k in CONFIG["moments"]}
    law = [out["opinions"]["gev"][k][0] for k in NAMES]
    out["shares"] = {str(k): moment_shares(law, k) for k in (1, *CONFIG["moments"])}
    out["running"] = running(rng)

    wet = days()[lambda d: d >= CONFIG["hill"]["wet"]].to_numpy()
    power = CONFIG["running"]["shapes"][0]
    u = rng.uniform(size=wet.size)
    # two made-up records with the same shape: a pure power, and a power that starts at zero, as rain does
    out["hill"] = dict(days=int(wet.size), rain=hill(wet), power=hill(u**-power), shifted=hill((u**-power - 1) / power))

    hot = seville().to_numpy()
    forced = on_grid(CONFIG["seville"])
    out["seville"] = said([forced.cells[k] for k in NAMES], forced.weights(sum(forced.each(v) for v in hot)))
    out["judge"] = judge(rng)
    (HERE / "fits/frechet.json").write_text(json.dumps(out, indent=1))

    for k, o in out["opinions"].items():
        print(k, {a: np.round(b, 2).tolist() for a, b in o.items()})
    print(len(y), y.max(), out["mle"], "broken", out["broken"])
    print("infinite", out["infinite"], "\nshares", out["shares"], "\nseville", out["seville"])
    for s, r in out["running"]["shapes"].items():
        print(s, "sd at the end", [round(a[-1], 2) for a in r["sd"]], "at 100", [round(a[np.searchsorted(out["running"]["at"], 100)], 2) for a in r["sd"]])
    for k in ("rain", "power", "shifted"):
        print(k, [(a, round(b, 2)) for a, b in list(zip(out["hill"][k]["k"], out["hill"][k]["shape"], strict=True))[::8]])
    for name, rows in out["judge"].items():
        for r in rows:
            print(name, r["years"], *(f"{k} {r[k]['error']:.0%} ({r[k]['bias']:+.0%}) {r[k]['inside']:.0%}" for k in ("gumbel", "gev", "frechet", "world")))
