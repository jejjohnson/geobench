"""Tutorial 4.5: four ways to an error bar on a return level, which of them hold the truth, and which level keeps its promise over the life of a building. Writes `fits/levels.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from laws import CONFIG as SHARED
from laws import ENDS, HERE, NAMES, level, log_density, on_grid, seville, three
from pyrox_xtreme.primitives import gev_icdf, gev_return_level, gev_survival
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit_weibull.py")
T = SHARED["period"]
WIDE = float(norm.isf(ENDS[1]))  # 1.645: so many standard errors to each side for 90 %
DROP = float(chi2.isf(1 - SHARED["inside"], 1)) / 2  # 1.35 nats: how far the likelihood may fall


def loss(v, y):
    """−log p(y | θ) of a GEV in NumPy, with v = (μ, log σ, ξ)."""
    place, width, shape = v[0], np.exp(v[1]), v[2] if abs(v[2]) > 1e-9 else 1e-9
    inside = 1 + shape * (y - place) / width
    if inside.min() <= 0 or shape <= -1:
        return 1e10
    log_t = -np.log(inside) / shape
    return len(y) * v[1] + (np.exp(log_t) - (1 + shape) * log_t).sum()


def likely(y, shape=-0.1):
    """The most likely location, scale and shape."""
    start = [y.mean() - 0.45 * y.std(), np.log(0.8 * y.std()), shape]
    v = minimize(loss, start, args=(y,), method="Nelder-Mead", options=SHARED["search"]).x
    return np.array([v[0], np.exp(v[1]), v[2]])


bent = jax.jit(jax.hessian(lambda v, y: -log_density(y, v[0], v[1], v[2]).sum()))
slope = jax.jit(jax.grad(lambda v, period: gev_return_level(period, v[0], v[1], v[2])))


def delta(best, y, period):
    """The delta method: the standard error of the level from the curvature of the likelihood at its top."""
    v = jnp.asarray(best)
    spread = np.linalg.inv(np.asarray(bent(v, jnp.asarray(y))))
    g = np.asarray(slope(v, float(period)))
    middle, error = float(level(period, *best)), float(np.sqrt(max(g @ spread @ g, 0)))
    return [middle, middle - WIDE * error, middle + WIDE * error]


def profile(y, period):
    """The best log-likelihood among the laws whose level is z, for each z."""
    asked = CONFIG["profile"]
    zs = np.linspace(asked["from"], asked["to"], asked["points"])
    width, shape = (g.ravel() for g in np.meshgrid(*(np.linspace(a, b, int(n)) for a, b, n in (asked["scale"], asked["shape"])), indexing="ij"))
    above = level(period, 0.0, width, shape)
    out = [float(sum(np.asarray(log_density(v, z - above, width, shape)) for v in y).max()) for z in zs]
    return zs, np.array(out)


def crossing(zs, score, top):
    """Where a profile falls `DROP` nats below its top, on both sides."""
    left, i = top - score, int(np.argmax(score))
    return [float(np.interp(-DROP, -left[: i + 1], zs[: i + 1])), float(np.interp(DROP, left[i:], zs[i:]))]


def judge(rng):
    """Made-up records with a known level: where each range misses it, and how often the levels are really passed."""
    asked, out = CONFIG["judge"], {}
    # a grid in units of each record's own average and spread, so that it serves heat and rain
    lines = [np.linspace(a, b, int(n)) for a, b, n in asked["grid"].values()]
    place, width, shape = (g.ravel() for g in np.meshgrid(*lines, indexing="ij"))
    levels = np.asarray(level(T, place, width, shape))
    order = np.argsort(levels)
    f = lambda a: jnp.asarray(a, "f4")
    p, s, x, ordered = f(place), f(width), f(shape), f(levels[order])

    @jax.jit
    def ask(z, centre, reach, spread):
        flat = jax.lax.scan(lambda t, v: (t + log_density(v, p, s, x), None), jnp.zeros_like(p), z)[0]
        top = flat.max()
        inside = flat > top - DROP
        low, high = jnp.where(inside, f(levels), jnp.inf).min(), jnp.where(inside, f(levels), -jnp.inf).max()
        w = jax.nn.softmax(flat - 0.5 * (((p - centre) / reach) ** 2 + (s / spread) ** 2 + (x / SHARED["prior"]["shape"]) ** 2))
        ends = jnp.interp(jnp.array(ENDS), jnp.cumsum(w[order]), ordered)
        # the level that a new year passes with a chance of 1 / T, with all the doubt inside
        halve = lambda _, v: (lambda c: jnp.where((w * gev_survival(c, p, s, x)).sum() > 1 / T, jnp.array([c, v[1]]), jnp.array([v[0], c])))(v.mean())
        sure = jax.lax.fori_loop(0, 20, halve, jnp.array([-1.0, 60.0], "f4")).mean()
        return low, high, ends, sure

    for name in ("seville", "valencia"):
        law = asked[name]
        true, unit = (law["location"], law["scale"], law["shape"]), law["unit"]
        truth, rows = float(level(T, *true)), []
        for n in asked["lengths"]:
            misses = {k: [0, 0] for k in ("delta", "profile", "posterior")}
            wide = {k: [] for k in misses}
            promise = {k: [] for k in ("best", "median", "predictive", "upper")}
            for u in rng.uniform(size=(asked["records"], n)):
                y = np.asarray(gev_icdf(jnp.asarray(u), *true))
                mean, sd = y.mean(), y.std()
                centre = (true[0] + (SHARED["prior"]["centre"] - asked["seville"]["location"]) * unit - mean) / sd
                low, high, ends, sure = (np.asarray(a) for a in ask(f((y - mean) / sd), centre, SHARED["prior"]["reach"] * unit / sd, SHARED["prior"]["spread"] * unit / sd))
                best = likely(y, np.sign(law["shape"]) * 0.1)
                middle, a, b = delta(best, y, T)
                ranges = dict(delta=(a, b), profile=(mean + sd * low, mean + sd * high), posterior=(mean + sd * ends[1], mean + sd * ends[2]))
                for k, (a, b) in ranges.items():
                    misses[k][0] += b < truth
                    misses[k][1] += a > truth
                    wide[k].append(b - a)
                for k, z in dict(best=middle, median=mean + sd * ends[0], predictive=mean + sd * sure, upper=mean + sd * ends[2]).items():
                    promise[k].append(float(gev_survival(z, *true)))
            many = asked["records"]
            rows.append(
                dict(
                    years=n,
                    misses={k: [v[0] / many, v[1] / many] for k, v in misses.items()},
                    width={k: float(np.median(v)) for k, v in wide.items()},
                    promise={k: float(np.mean(v)) for k, v in promise.items()},
                )
            )
        out[name] = dict(truth=truth, rows=rows)
    return out


if __name__ == "__main__":
    top, rng = seville(), np.random.default_rng(CONFIG["seed"])
    y = top.to_numpy()
    best = likely(y)
    out = dict(first=int(top.index[0].year), maxima=y.tolist(), best=best.tolist())
    paper = np.linspace(*CONFIG["curve"][:2], int(CONFIG["curve"][2]))
    every = {**{str(t): t for t in CONFIG["periods"]}, **{f"x{i}": -1 / np.expm1(-np.exp(-x)) for i, x in enumerate(paper)}}

    grid = on_grid(FIT["grid"])
    cells = [grid.cells[k] for k in NAMES]
    w = grid.weights(sum(grid.each(v) for v in y))
    flat = on_grid(CONFIG["region"])
    near = [flat.cells[k] for k in NAMES]
    score = sum(flat.each(v) for v in y)
    keep = score > -loss([best[0], np.log(best[1]), best[2]], y) - DROP
    near = [c[keep] for c in near]
    u = rng.uniform(size=(CONFIG["bootstrap"], len(y)))
    again = np.array([likely(row) for row in np.asarray(gev_icdf(jnp.asarray(u), *best))]).T

    ways = dict(
        delta=lambda t: delta(best, y, t),
        profile=lambda t: [float(level(t, *best)), float(level(t, *near).min()), float(level(t, *near).max())],
        bootstrap=lambda t: np.quantile(level(t, *again), ENDS).tolist(),
        posterior=lambda t: three(level(t, *cells), w),
    )
    said = {k: {name: way(t) for name, t in every.items()} for k, way in ways.items()}
    out["ways"] = {k: {str(t): v[str(t)] for t in CONFIG["periods"]} for k, v in said.items()}
    out["curves"] = dict(paper=paper.tolist(), **{k: [v[f"x{i}"] for i in range(len(paper))] for k, v in said.items()})

    # the three pictures of one level
    out["pictures"] = {}
    for t in CONFIG["shown"]:
        zs, one = profile(y, t)
        middle, low, high = out["ways"]["delta"][str(t)]
        bend = ((zs - middle) / ((high - low) / 2 / WIDE)) ** 2 / 2
        edges = np.append(zs, zs[-1] + zs[1] - zs[0]) - (zs[1] - zs[0]) / 2
        bars = gaussian_filter1d(np.histogram(level(t, *cells), edges, weights=w)[0], CONFIG["smooth"])  # the cells of the grid leave spikes
        out["pictures"][str(t)] = dict(z=zs.tolist(), profile=(one - one.max()).tolist(), delta=(-bend).tolist(), posterior=(bars / bars.max()).tolist(), crossing=crossing(zs, one, one.max()))

    # how often a year passes 1995, and levels for a building
    storm = 1 / np.maximum(np.asarray(gev_survival(CONFIG["storm"], *map(jnp.asarray, cells))), 1e-9)
    out["storm"] = three(storm, w)
    v = np.linspace(*CONFIG["design"]["levels"][:2], int(CONFIG["design"]["levels"][2]))
    law = [jnp.asarray(c[w > 1e-10]) for c in cells]
    stay = np.log1p(-np.array([np.asarray(gev_survival(z, *law)) for z in v]))  # log F, a row for each level
    out["design"] = []
    for life in CONFIG["design"]["lives"]:
        ever = -np.expm1(life * stay) @ (w[w > 1e-10] / w[w > 1e-10].sum())
        for chance in CONFIG["design"]["chances"]:
            period = 1 / -np.expm1(np.log1p(-chance) / life)
            out["design"].append(dict(life=life, chance=chance, period=float(period), level=three(level(period, *cells), w), predictive=float(np.interp(-chance, -ever, v))))
    out["judge"] = judge(rng)
    (HERE / "fits/levels.json").write_text(json.dumps(out, indent=1))

    print("best", np.round(best, 3), "storm", np.round(out["storm"]))
    for k, r in out["ways"].items():
        print(k, {t: np.round(b, 2).tolist() for t, b in r.items()})
    print("crossings", {t: np.round(p["crossing"], 2).tolist() for t, p in out["pictures"].items()})
    for d in out["design"]:
        print(d["life"], d["chance"], round(d["period"]), np.round(d["level"], 1), round(d["predictive"], 1))
    for k, r in out["judge"].items():
        for q in r["rows"]:
            print(k, round(r["truth"], 1), q["years"], {a: np.round(b, 3).tolist() for a, b in q["misses"].items()}, {a: round(b, 1) for a, b in q["width"].items()}, {a: round(100 * b, 2) for a, b in q["promise"].items()})
