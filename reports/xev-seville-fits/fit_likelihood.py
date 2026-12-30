"""Tutorial 6.1: the way to the most likely GEV, its error bars from the curvature, which years decide the shape, and what a short record does to all of it. Writes `fits/likelihood.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from laws import CONFIG as SHARED
from laws import level, seville
from pyrox_xtreme.primitives import gev_icdf
from scipy.optimize import minimize
from scipy.stats import norm
from shared import HERE, climb, climb_all, gumbel_start, loss, newton_step

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIDE = float(
    norm.isf((1 - SHARED["inside"]) / 2)
)  # so many standard errors to each side for 90 %
value, slope = jax.jit(loss), jax.jit(jax.grad(loss))
curve = jax.jit(jax.hessian(loss))


def natural(v):
    return [float(v[0]), float(np.exp(v[1])), float(v[2])]


def descend(v, y, steps, rate):
    """Plain steps down the slope, all of the same rate."""
    out = [np.asarray(v)]
    for _ in range(steps):
        v = v - rate * slope(v, y)
        out.append(np.asarray(v))
        if not np.isfinite(out[-1]).all() or not np.isfinite(value(v, y)):
            break
    return out


def careful(v, y, steps):
    """Newton's steps, damped, as `shared.climb` takes them."""
    out, step = [np.asarray(v)], jax.jit(newton_step)
    for _ in range(steps):
        out.append(np.asarray(step(jnp.asarray(out[-1]), y)))
    return out


def blunt(v, y, steps):
    """Newton's steps as they come."""
    out = [np.asarray(v)]
    for _ in range(steps):
        v = v - np.linalg.solve(np.asarray(curve(v, y)), np.asarray(slope(v, y)))
        out.append(np.asarray(v))
        if not np.isfinite(value(v, y)):
            break
    return out


def bfgs(v, y, steps, with_slope=True):
    """SciPy's BFGS, with the gradient from JAX or from small steps."""
    out = [np.asarray(v)]
    safe = lambda u: float(
        np.nan_to_num(value(jnp.asarray(u), y), nan=1e10, posinf=1e10)
    )
    of = (
        (lambda u: np.nan_to_num(np.asarray(slope(jnp.asarray(u), y))))
        if with_slope
        else None
    )
    found = minimize(
        safe,
        out[0],
        jac=of,
        method="BFGS",
        options={"maxiter": steps},
        callback=lambda u: out.append(np.array(u)),
    )
    return out, int(found.nfev)


def path(steps, y, top):
    """A path in natural units, how many nats each step is below the top, and the steps it took to get close."""
    lost = [float(value(jnp.asarray(v), y)) - top for v in steps]
    near = [i for i, q in enumerate(lost) if q < CONFIG["close"]]
    ok = [i for i, q in enumerate(lost) if np.isfinite(q)]
    return dict(
        at=[natural(steps[i]) for i in ok],
        lost=[lost[i] for i in ok],
        steps=near[0] if near else None,
        broke=len(ok) < len(lost),
    )


def ways(y, top):
    out = {}
    for name, start in CONFIG["starts"].items():
        v = jnp.array([start[0], np.log(start[1]), start[2]])
        out[name] = dict(
            slope=path(
                descend(v, y, CONFIG["descent"]["steps"], CONFIG["descent"]["rate"]),
                y,
                top,
            ),
            blunt=path(blunt(v, y, CONFIG["steps"]), y, top),
            newton=path(careful(v, y, CONFIG["steps"]), y, top),
            bfgs=path(bfgs(v, y, CONFIG["steps"])[0], y, top),
        )
    return out


def many_starts(y, top, rng):
    """How many random starts allow the record at all, and how many of those each way brings to the top."""
    box = CONFIG["random"]
    draws = rng.uniform(
        [a for a, _ in box["box"].values()],
        [b for _, b in box["box"].values()],
        size=(box["starts"], 3),
    )
    draws[:, 1] = np.log(draws[:, 1])
    allowed = [v for v in draws if np.isfinite(value(jnp.asarray(v), y))]
    got = lambda v: bool(
        float(np.nan_to_num(value(jnp.asarray(v), y), nan=1e10)) - top < CONFIG["close"]
    )
    out = dict(allowed=len(allowed) / len(draws))
    asked = allowed[: box["tried"]]
    out["blunt"] = np.mean([got(blunt(v, y, CONFIG["steps"])[-1]) for v in asked])
    out["newton"] = np.mean([got(careful(v, y, CONFIG["steps"])[-1]) for v in asked])
    out["bfgs"] = np.mean([got(bfgs(v, y, box["steps"])[0][-1]) for v in asked])
    return {k: float(v) for k, v in out.items()}


def surface(y):
    """The best log-likelihood for each scale and shape, when the location may be anything."""
    lines = [np.linspace(a, b, int(n)) for a, b, n in CONFIG["surface"].values()]
    place, width, shape = (jnp.asarray(q) for q in lines)
    one = jax.vmap(
        lambda m, s, x: loss(jnp.array([m, jnp.log(s), x]), y), (0, None, None)
    )
    lost = jax.lax.map(
        lambda x: jax.vmap(
            lambda s: jnp.nan_to_num(one(place, s, x), nan=jnp.inf).min()
        )(width),
        shape,
    )
    return dict(scale=lines[1].tolist(), shape=lines[2].tolist(), lost=np.asarray(lost))


def votes(y, v, spread):
    """How each year pulls on each unknown at the top, and what the fit would be without it."""
    pull = np.asarray(
        jax.vmap(jax.grad(loss), (None, 0))(v, y[:, None])
    )  # −∇ log f, a row for each year
    n = len(y)
    without = climb_all(
        jnp.asarray(np.array([np.delete(np.asarray(y), i) for i in range(n)]))
    )[0]
    laws = np.array([natural(q) for q in without])
    return dict(
        pull=(-pull[:, 2]).tolist(),
        guess=(np.asarray(v)[2] + pull @ np.asarray(spread)[:, 2]).tolist(),
        shape=laws[:, 2].tolist(),
        level=np.asarray(level(SHARED["period"], *laws.T)).tolist(),
    )


def judge(rng):
    """Made-up records with a known shape: the shapes that come out, and the error bars they come with."""
    asked, out = CONFIG["judge"], {}
    for name, shape in asked["shapes"].items():
        rows, true = [], (asked["location"], asked["scale"], shape)
        for n in asked["lengths"]:
            u = jnp.asarray(rng.uniform(size=(asked["records"], n)))
            v, spread, top = (np.asarray(q) for q in climb_all(gev_icdf(u, *true)))
            got, error = v[top, 2], np.sqrt(spread[top, 2, 2])
            bins = np.histogram(
                np.clip(v[:, 2], *asked["bins"][:2]),
                np.linspace(*asked["bins"][:2], int(asked["bins"][2]) + 1),
            )[0]
            rows.append(
                dict(
                    years=n,
                    top=float(top.mean()),
                    spread=float(got.std()),
                    bias=float(got.mean() - shape),
                    error=float(np.median(error)),
                    inside=float((abs(got - shape) < WIDE * error).mean()),
                    absurd=float(
                        (
                            (v[:, 2] < asked["believable"][0])
                            | (v[:, 2] > asked["believable"][1])
                        ).mean()
                    ),
                    bins=(bins / len(v)).tolist(),
                )
            )
        out[name] = dict(shape=shape, rows=rows)
    return out


if __name__ == "__main__":
    record, rng = seville(), np.random.default_rng(CONFIG["seed"])
    y = jnp.asarray(record.to_numpy())
    v, spread, _ = climb(y)
    top = float(value(v, y))
    out = dict(
        first=int(record.index[0].year), maxima=y.tolist(), best=natural(v), lost=top
    )
    error = np.sqrt(np.diag(np.asarray(spread)))
    out["error"] = [float(error[0]), float(error[1] * np.exp(v[1])), float(error[2])]
    out["together"] = (np.asarray(spread) / np.outer(error, error)).tolist()
    out["curvature"] = np.linalg.eigvalsh(np.asarray(curve(v, y))).tolist()
    seen = surface(y)
    seen["lost"] = (seen["lost"] - top).tolist()
    out["surface"] = seen
    out["ways"] = ways(y, top)
    out["starts"] = many_starts(y, top, rng)
    start, most = gumbel_start(y), CONFIG["random"]["steps"]
    out["by_steps"] = dict(
        slope=bfgs(start, y, most)[1], steps=bfgs(start, y, most, False)[1]
    )
    out["votes"] = votes(y, v, spread)
    out["judge"] = judge(rng)
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(out, indent=1).replace("Infinity", "null")
    (HERE / "fits/likelihood.json").write_text(text)

    print(
        "best",
        np.round(out["best"], 3),
        "error",
        np.round(out["error"], 3),
        "lost",
        round(top, 2),
    )
    print(
        "together",
        np.round(out["together"], 2).tolist(),
        "curvature",
        np.round(out["curvature"], 1),
    )
    for name, each in out["ways"].items():
        print(
            name,
            {
                k: (
                    q["steps"],
                    q["broke"],
                    np.round(q["at"][-1], 2).tolist(),
                    round(q["lost"][-1], 3),
                )
                for k, q in each.items()
            },
        )
    print(out["starts"], out["by_steps"])
    q = out["votes"]
    for i in np.argsort(q["level"])[[0, 1, 2, -3, -2, -1]]:
        print(
            out["first"] + i,
            float(y[i]),
            "shape without",
            round(q["shape"][i], 3),
            "guess",
            round(q["guess"][i], 3),
            "level",
            round(q["level"][i], 2),
            "pull",
            round(q["pull"][i], 2),
        )
    for k, r in out["judge"].items():
        for a in r["rows"]:
            print(k, {b: np.round(c, 3).tolist() for b, c in a.items() if b != "bins"})
