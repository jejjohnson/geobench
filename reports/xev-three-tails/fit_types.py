"""Tutorial 4.1: where the GEV comes from, what a longer block does to it, and which of the three types Seville has. Writes `fits/types.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from laws import HERE, NAMES, ceiling, level, log_density, on_grid, seville, three
from pyrox_xtreme.primitives import gev_cdf, gev_icdf
from scipy.optimize import minimize
from scipy.stats import expon, norm, pareto, uniform

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T = CONFIG["period"]
PARENTS = {
    "uniform": (uniform(), -1.0),
    "normal": (norm(), 0.0),
    "exponential": (expon(), 0.0),
    "pareto": (pareto(CONFIG["pareto"]), 1 / CONFIG["pareto"]),
}


def distance(parent, shape, n):
    """The largest gap between the law of the maximum of n values, F(x)ⁿ, and its limit, once their place and width agree: Fⁿ(b) = 1/e, and −log(−log Fⁿ) has the slope 1/a there."""
    b = parent.ppf(np.exp(-1 / n))
    a = parent.cdf(b) / (n * parent.pdf(b))
    z = np.linspace(*CONFIG["compared_over"])
    exact = np.exp(n * parent.logcdf(b + a * z))
    return float(np.abs(exact - np.asarray(gev_cdf(z, 0.0, 1.0, shape))).max())


def best(y, sign=None):
    """The most likely GEV, or the most likely one of a type: `sign` is −1, 0 or 1."""

    def loss(v):
        shape = 0.0 if sign == 0 else sign * np.exp(v[2]) if sign else v[2]
        total = -float(log_density(y, v[0], np.exp(v[1]), shape).sum())
        return total if np.isfinite(total) else 1e10

    start = [y.mean() - 0.5 * y.std(), np.log(0.8 * y.std()), np.log(0.1) if sign else -0.1]
    found = minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-9))
    place, width, bend = found.x
    shape = 0.0 if sign == 0 else sign * np.exp(bend) if sign else bend
    fit = (float(place), float(np.exp(width)), float(shape))
    return dict(best=fit, score=-float(found.fun), level=float(level(T, *fit)))


def longer(k, location, scale, shape):
    """The GEV of the maximum of k blocks: the same shape, and Gᵏ = G with another place and width."""
    bent = np.abs(shape) > 1e-9
    safe = np.where(bent, shape, 1.0)
    move = np.where(bent, np.expm1(safe * np.log(k)) / safe, np.log(k))
    return location + scale * move, scale * k**shape, shape


def signs(rng):
    """How often a record says which type it is, for records of several lengths from three laws."""
    asked = CONFIG["signs"]
    grid = on_grid(asked["grid"])
    cells = [jnp.asarray(grid.cells[k], "f4") for k in NAMES]
    prior, below = jnp.asarray(grid.prior, "f4"), jnp.asarray(grid.cells["shape"] < 0)
    shapes = np.linspace(*asked["grid"]["shape"][:2], int(asked["grid"]["shape"][2]))

    @jax.jit
    def ask(y):
        total = jax.lax.scan(lambda t, v: (t + log_density(v, *cells), None), prior, y)[0]
        w = jax.nn.softmax(total)
        each = w.reshape(-1, len(shapes)).sum(0)
        middle = jnp.interp(0.5, jnp.cumsum(each) - 0.5 * each, shapes)
        return jnp.where(below, w, 0).sum(), middle

    out = {}
    for name, shape in asked["shapes"].items():
        rows = []
        for n in asked["lengths"]:
            u = rng.uniform(size=(asked["records"], n))
            y = np.asarray(gev_icdf(jnp.asarray(u), asked["location"], asked["scale"], shape))
            chance, middle = np.array([ask(jnp.asarray(row, "f4")) for row in y]).T
            rows.append(
                dict(
                    years=n,
                    ceiling=float((chance > asked["sure"]).mean()),
                    heavy=float((chance < 1 - asked["sure"]).mean()),
                    middles=np.sort(middle).round(3).tolist(),
                )
            )
        out[name] = rows
    return out


if __name__ == "__main__":
    top, rng = seville(), np.random.default_rng(CONFIG["seed"])
    y = top.to_numpy()
    out = dict(first=int(top.index[0].year), maxima=y.tolist())
    out["parents"] = {
        name: [distance(parent, shape, n) for n in CONFIG["sizes"]]
        for name, (parent, shape) in PARENTS.items()
    }

    grid = on_grid(CONFIG["grid"])
    cells = [grid.cells[k] for k in NAMES]
    w = grid.weights(sum(grid.each(v) for v in y))
    middle = [three(c, w)[0] for c in cells]
    ends = ceiling(*cells)
    out["all"] = dict(
        {k: three(c, w) for k, c in zip(NAMES, cells, strict=True)},
        level=three(level(T, *cells), w),
        ceiling=three(np.minimum(ends, 1e6), w),
        negative=float(w[cells[2] < 0].sum()),
    )
    out["mle"] = best(y)
    out["types"] = {name: best(y, sign) for name, sign in (("weibull", -1), ("gumbel", 0), ("frechet", 1))}

    # what the three numbers do to the mean, the spread and the most common value, for the median law
    law = np.asarray(gev_icdf(jnp.asarray((np.arange(200000) + 0.5) / 200000), *middle))
    out["middle"] = dict(law=middle, mean=float(law.mean()), sd=float(law.std()), median=float(np.median(law)), under=float(gev_cdf(middle[0], *middle)), seen_over=int((y > middle[0]).sum()))

    # blocks of several years: what the yearly law says about them, and a fit of their own
    x = np.linspace(*CONFIG["paper"])
    share = np.exp(-np.exp(-x))
    out["paper"] = x.tolist()
    out["blocks"] = {}
    for k in CONFIG["blocks"]:
        many = len(y) // k
        mine = y[: many * k].reshape(many, k).max(1)
        moved = longer(k, *cells)
        own = on_grid(CONFIG["grid"])
        v = own.weights(sum(own.each(m) for m in mine))
        curves = [three(np.asarray(gev_icdf(p, *map(jnp.asarray, moved))), w) for p in share]
        out["blocks"][str(k)] = dict(
            maxima=mine.tolist(),
            said={n: three(c, w) for n, c in zip(NAMES, moved, strict=True)},
            own={n: three(c, v) for n, c in zip(NAMES, cells, strict=True)},
            mle=best(mine)["best"],
            curve=curves,
        )
    out["signs"] = signs(rng)
    (HERE / "fits/types.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("parents", "all", "mle", "types", "middle")}, indent=1))
    for k, b in out["blocks"].items():
        print(k, len(b["maxima"]), b["said"], b["own"], b["mle"])
    for name, rows in out["signs"].items():
        print(name, [(r["years"], r["ceiling"], r["heavy"], np.quantile(r["middles"], [0.05, 0.5, 0.95]).round(2).tolist()) for r in rows])
