"""Tutorial 4.2: what the straight line says about Seville, for which months it is right, and when a wrong law with two numbers beats a right one with three. Writes `fits/gumbel.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from laws import HERE, NAMES, SEVILLE, best, level, log_density, on_grid, seville, three
from laws import CONFIG as SHARED
from pyrox_xtreme.primitives import gev_icdf
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T = SHARED["period"]
LAWS = {"gumbel": "line", "gev": "grid"}


def said(grid, w):
    """The three numbers of a posterior and the levels it gives."""
    cells = [grid.cells[k] for k in NAMES]
    out = {k: three(c, w) for k, c in zip(NAMES, cells, strict=True)}
    out["levels"] = {str(t): three(level(t, *cells), w) for t in CONFIG["steps"]}
    return out


def by_hand(y):
    """The two numbers of a Gumbel without any fitting: from the mean and the spread, and from a line through the ranked maxima."""
    scale = y.std(ddof=1) * np.sqrt(6) / np.pi
    x = -np.log(-np.log(np.arange(1, len(y) + 1) / (len(y) + 1)))
    slope, height = np.polyfit(x, np.sort(y), 1)
    return dict(moments=[y.mean() - np.euler_gamma * scale, scale], line=[height, slope])


def growing(y):
    """The level after each year of the record, under both laws."""
    out = {}
    for law, axes in LAWS.items():
        grid = on_grid(CONFIG[axes])
        levels, total, rows = level(T, *(grid.cells[k] for k in NAMES)), 0.0, []
        for n, v in enumerate(y, 1):
            total = total + grid.each(v)
            if n >= CONFIG["from"]:
                rows.append(three(levels, grid.weights(total)))
        out[law] = rows
    return out


def months():
    """The hottest day of each January, of each February, and so on: a posterior for each."""
    asked = CONFIG["months"]
    days = pd.read_csv(SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True)
    days = days.highest[days.index.year <= SHARED["last"]]
    tops = days.groupby([days.index.month, days.index.year]).agg(["max", "count"])
    out = []
    for m in range(1, 13):
        y = tops.loc[m]
        y = y["max"][y["count"] >= 25].to_numpy()
        prior = dict(SHARED["prior"], centre=float(y.mean()), reach=asked["reach"])
        place = [y.mean() - asked["width"], y.mean() + asked["width"], asked["places"]]
        rows = dict(maxima=np.sort(y).tolist())
        for law, shape in (("gumbel", [0.0, 0.0, 1]), ("gev", asked["shape"])):
            grid = on_grid(dict(location=place, scale=asked["scale"], shape=shape), prior)
            w = grid.weights(sum(grid.each(v) for v in y))
            rows[law] = said(grid, w)
        rows["negative"] = float(w[grid.cells["shape"] < 0].sum())
        rows["gain"] = best(y)["score"] - best(y, 0)["score"]
        out.append(rows)
    return out


def trade(rng):
    """The error of the level from made-up records of several lengths and shapes, for the line and for the full law."""
    asked, askers = CONFIG["trade"], {}
    for law, axes in LAWS.items():
        grid = on_grid(asked[axes])
        cells = [jnp.asarray(grid.cells[k], "f4") for k in NAMES]
        prior, levels = jnp.asarray(grid.prior, "f4"), level(T, *(grid.cells[k] for k in NAMES))
        order = np.argsort(levels)

        def ask(y, cells=cells, prior=prior, order=order, levels=jnp.asarray(levels[order], "f4")):
            total = jax.lax.scan(lambda t, v: (t + log_density(v, *cells), None), prior, y)[0]
            return jnp.interp(0.5, jnp.cumsum(jax.nn.softmax(total)[order]), levels)

        askers[law] = jax.jit(ask)
    out = []
    for shape in asked["shapes"]:
        law = (asked["location"], asked["scale"], shape)
        truth, rows = float(level(T, *law)), []
        for n in asked["lengths"]:
            y = np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=(asked["records"], n))), *law))
            off = {k: np.array([float(f(jnp.asarray(r, "f4"))) for r in y]) - truth for k, f in askers.items()}
            rows.append(
                dict(
                    years=n,
                    wins=float((abs(off["gumbel"]) < abs(off["gev"])).mean()),
                    **{k: dict(rmse=float(np.sqrt((v**2).mean())), bias=float(v.mean()), sd=float(v.std())) for k, v in off.items()},
                )
            )
        out.append(dict(shape=shape, truth=truth, rows=rows))
    return out


def normals():
    """The largest of n normal values: its exact levels, and the closest line and the closest GEV, all in units of the line's slope."""
    many, x = CONFIG["normal"]["quantiles"], np.linspace(*CONFIG["paper"])
    share, out = (np.arange(many) + 0.5) / many, []
    for n in CONFIG["normal"]["sizes"]:
        exact = lambda u, n=n: norm.isf(-np.expm1(np.log(u) / n))
        y = exact(share)
        # a unit of the size of Seville's, so that the search starts at the right place
        fits = {k: best(10 * y, s)["best"] for k, s in (("gumbel", 0), ("gev", None))}
        fits = {k: (a / 10, b / 10, c) for k, (a, b, c) in fits.items()}
        place, unit, _ = fits["gumbel"]
        scaled = lambda v, a=place, b=unit: ((np.asarray(v) - a) / b).tolist()
        out.append(
            dict(
                n=n,
                shape=fits["gev"][2],
                exact=scaled(exact(np.exp(-np.exp(-x)))),
                gev=[(fits["gev"][0] - place) / unit, fits["gev"][1] / unit, fits["gev"][2]],
                levels={str(t): dict(exact=scaled(exact(1 - 1 / t)), **{k: scaled(level(t, *f)) for k, f in fits.items()}) for t in CONFIG["steps"]},
            )
        )
    return out


if __name__ == "__main__":
    top, rng = seville(), np.random.default_rng(CONFIG["seed"])
    y = top.to_numpy()
    out = dict(first=int(top.index[0].year), maxima=y.tolist(), hand=by_hand(y), paper=np.linspace(*CONFIG["paper"]).tolist())
    out["mle"] = {k: best(y, s)["best"] for k, s in (("gumbel", 0), ("gev", None))}
    for law, axes in LAWS.items():
        grid = on_grid(CONFIG[axes])
        out[law] = said(grid, grid.weights(sum(grid.each(v) for v in y)))
    out["growing"] = growing(y)
    out["months"] = months()
    out["normals"] = normals()
    out["trade"] = trade(rng)
    (HERE / "fits/gumbel.json").write_text(json.dumps(out, indent=1))

    print({k: np.round(v, 2).tolist() for k, v in out["hand"].items()}, {k: np.round(v, 2).tolist() for k, v in out["mle"].items()})
    for law in LAWS:
        print(law, {k: np.round(v, 2).tolist() for k, v in {**out[law], **out[law].pop("levels")}.items() if k != "levels"})
        print("  after", {n: np.round(out["growing"][law][n - CONFIG["from"]], 1).tolist() for n in (10, 20, 30, 40, 50, 60, 72)})
    for m, r in enumerate(out["months"], 1):
        print(m, len(r["maxima"]), "shape", np.round(r["gev"]["shape"], 2), "neg", round(r["negative"], 2), "gain", round(r["gain"], 1), "100 y", np.round(r["gumbel"]["levels"][str(T)], 1), np.round(r["gev"]["levels"][str(T)], 1), "max", r["maxima"][-1])
    for r in out["normals"]:
        print(r["n"], round(r["shape"], 3), {t: {k: round(float(v), 2) for k, v in q.items()} for t, q in r["levels"].items()})
    for r in out["trade"]:
        for q in r["rows"]:
            print(r["shape"], q["years"], "wins", round(q["wins"], 2), *(f"{k} {q[k]['rmse']:.2f} ({q[k]['bias']:+.2f}, {q[k]['sd']:.2f})" for k in LAWS))
