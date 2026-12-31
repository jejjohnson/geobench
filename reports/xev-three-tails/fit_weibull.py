"""Tutorial 4.4: the ceiling of a tail that ends, how it moved with every hot year, what a known one is worth. Writes `fits/weibull.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from laws import CONFIG as SHARED
from laws import ENDS, HERE, NAMES, ceiling, level, log_density, on_grid, seville, three
from pyrox_xtreme.primitives import gev_icdf
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from geobench.tutorials.gev import gev_log_prior
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T = SHARED["period"]


def loss(v, y):
    """−log p(y | θ) of a GEV in NumPy, for the thousands of fits here."""
    place, width, shape = v[0], np.exp(v[1]), v[2] if abs(v[2]) > 1e-9 else 1e-9
    inside = 1 + shape * (y - place) / width
    if inside.min() <= 0:
        return 1e10
    log_t = -np.log(inside) / shape
    return len(y) * v[1] + (np.exp(log_t) - (1 + shape) * log_t).sum()


def likely(y):
    """The most likely location, scale and shape, starting above ξ = −1 and staying there."""
    start = [y.mean() - 0.45 * y.std(), np.log(y.std()), -0.2]
    held = lambda v: loss(v, y) if v[2] > -1 else 1e10
    v = minimize(held, start, method="Nelder-Mead", options=SHARED["search"]).x
    return float(v[0]), float(np.exp(v[1])), float(v[2])


def ends(cells, w):
    """The ceiling: median and range, with None where there is none, and the chance that there is one."""
    far = 1e6
    out = three(np.minimum(ceiling(*cells), far), w)
    return dict(ceiling=[v if v < CONFIG["ends"] else None for v in out], negative=float(w[cells[2] < 0].sum()))


def growing(y, grid, cells):
    """The ceiling after each year of the record: of the best law, and of the posterior."""
    total, rows = 0.0, []
    for n, v in enumerate(y, 1):
        total = total + grid.each(v)
        if n >= CONFIG["from"]:
            top = float(ceiling(*map(np.asarray, likely(y[:n]))))
            rows.append(dict(ends(cells, grid.weights(total)), best=top if top < CONFIG["ends"] else None))
    return rows


def known(y):
    """The posterior when the ceiling is known: two numbers are left, since ξ = −σ / (c − μ)."""
    axes = [np.linspace(*map(float, a[:2]), int(a[2])) for a in CONFIG["cap_grid"].values()]
    place, width = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
    prior, out = gev_log_prior(SHARED["prior"]), []
    a, b, many = CONFIG["caps"]
    for c in np.linspace(a, b, int(many)):
        shape = -width / (c - place)
        total = sum(np.asarray(log_density(v, place, width, shape)) for v in y)
        full = total + prior(place, width, shape)
        w = softmax(full)
        i = full.argmax()
        out.append(
            dict(cap=float(c), evidence=float(logsumexp(total + prior(place, width, 0.0 * shape))), level=three(level(T, place, width, shape), w), best=[float(v[i]) for v in (place, width, shape)])
        )
    return out


def made(rng):
    """Records with a known ceiling: what the best law and the posterior say about it."""
    asked = CONFIG["made"]
    law = (asked["location"], asked["scale"], asked["shape"])
    truth = float(ceiling(*map(np.asarray, law)))
    grid = on_grid(asked["grid"])
    cells = [grid.cells[k] for k in NAMES]
    top = np.minimum(ceiling(*cells), 1e3)
    order = np.argsort(top)
    fast, prior = [jnp.asarray(c, "f4") for c in cells], jnp.asarray(grid.prior, "f4")
    ordered = jnp.asarray(top[order], "f4")

    @jax.jit
    def ask(y):
        total = jax.lax.scan(lambda t, v: (t + log_density(v, *fast), None), prior, y)[0]
        return jnp.interp(jnp.array(ENDS), jnp.cumsum(jax.nn.softmax(total)[order]), ordered)

    rows = []
    for n in asked["lengths"]:
        draw = lambda many: np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=(asked["records"], many))), *law))
        y, later = draw(n), draw(asked["after"]).max(1)
        said = np.array([ask(jnp.asarray(r, "f4")) for r in y])
        best = np.array([ceiling(*map(np.asarray, likely(r))) for r in y])
        tidy = lambda v: [round(float(a), 2) if a < CONFIG["ends"] else None for a in v]
        shown = np.argsort(best[: asked["shown"]])
        rows.append(
            dict(
                years=n,
                inside=float(((said[:, 1] <= truth) & (truth <= said[:, 2])).mean()),
                low=float((best < truth).mean()),
                passed=float((later > best).mean()),
                width=tidy([np.median(said[:, 2] - said[:, 1])])[0],
                middle=tidy(np.quantile(best, [0.05, 0.5, 0.95])),
                posterior=tidy(np.quantile(said[:, 0], [0.05, 0.5, 0.95])),
                records=[dict(best=tidy([best[i]])[0], said=tidy(said[i]), hottest=round(float(y[i].max()), 2)) for i in shown],
            )
        )
    return dict(truth=truth, rows=rows)


if __name__ == "__main__":
    top, rng = seville(), np.random.default_rng(CONFIG["seed"])
    y = top.to_numpy()
    out = dict(first=int(top.index[0].year), maxima=y.tolist(), mle=likely(y))
    grid = on_grid(CONFIG["grid"])
    cells = [grid.cells[k] for k in NAMES]
    w = grid.weights(sum(grid.each(v) for v in y))
    law = [three(c, w)[0] for c in cells]
    out["law"] = law
    out["ends"] = ends(cells, w)
    out["levels"] = {str(t): three(level(t, *cells), w) for t in CONFIG["steps"]}
    paper = np.linspace(-1.6, np.log(1e6), 60)
    share = np.exp(-np.exp(-paper))
    out["curve"] = dict(paper=paper.tolist(), levels=[three(np.asarray(gev_icdf(p, *map(jnp.asarray, cells))), w) for p in share])
    # how rare is a year within `near` of the ceiling, under the median law?
    out["near"] = float((-law[2] * CONFIG["near"] / law[1]) ** (1 / law[2]))
    # the hottest day of a neighbour cuts the ceilings below it
    keep = np.where(ceiling(*cells) > CONFIG["neighbour"], w, 0)
    out["cut"] = dict(ends(cells, keep / keep.sum()), kept=float(keep.sum()), shape=three(cells[2], keep / keep.sum()), level=three(level(T, *cells), keep / keep.sum()))
    out["growing"] = growing(y, grid, cells)
    out["known"] = known(y)
    out["made"] = made(rng)
    (HERE / "fits/weibull.json").write_text(json.dumps(out, indent=1))

    print("law", np.round(law, 3), "mle", np.round(out["mle"], 3), float(ceiling(*map(np.asarray, out["mle"]))), out["ends"], "near", out["near"])
    print("levels", {k: np.round(v, 1).tolist() for k, v in out["levels"].items()}, "\ncut", out["cut"])
    for i, r in enumerate(out["growing"]):
        if i % 6 == 0 or out["first"] + CONFIG["from"] - 1 + i in (1994, 1995, 1996):
            print(out["first"] + CONFIG["from"] - 1 + i, r)
    for r in out["known"][::6]:
        print(round(r["cap"], 1), round(r["evidence"], 2), np.round(r["level"], 2), np.round(r["best"], 2))
    for r in out["made"]["rows"]:
        print({k: v for k, v in r.items() if k != "records"})
