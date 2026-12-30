"""The sea temperatures that ships reported in January 1984: a likelihood whose curvature can be negative.

pixi run dvc repro reports/gp-winter-birds/dvc.yaml:ships
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import cho_solve
from model import (
    BOX,
    FLOOR,
    HERE,
    NU,
    SEED,
    START,
    WATER,
    climb,
    height,
    kernel,
    named,
    prior,
    regression,
    smooth,
    top,
    walk,
    water,
)

from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ROUNDS, WARM = CONFIG["rounds"], CONFIG["warm"]


def true_draws(key, p, data):
    """Draws of p(f | y). Student-t noise is Gaussian noise whose variance differs from reading to reading, so draw both in turn."""
    K, mean, square = prior(p, data.where), p[0], jnp.exp(2 * p[4])
    n, L = len(data.y), jnp.linalg.cholesky(prior(p, data.where))

    def step(w, key):
        a, b, c = jax.random.split(key, 3)
        lam = w / square
        weights, root, s = regression(K, mean, lam * data.y, lam)
        wave = L @ jax.random.normal(a, (n,))
        seen = wave + jax.random.normal(b, (n,)) / jnp.sqrt(lam)
        f = mean + K @ (weights - s * cho_solve((root, True), s * seen)) + wave
        return jax.random.gamma(c, (NU + 1) / 2, (n,)) * 2 / (
            NU + (data.y - f) ** 2 / square
        ), f

    return jax.lax.scan(step, jnp.ones(n), jax.random.split(key, ROUNDS))[1][WARM:]


@jax.jit
@jax.value_and_grad
def plain(p, data):
    """−log p(y) with Gaussian noise."""
    L = jnp.linalg.cholesky(
        prior(p, data.where) + jnp.exp(2 * p[4]) * jnp.eye(len(data.y))
    )
    z = jax.scipy.linalg.solve_triangular(L, data.y - p[0], lower=True)
    return 0.5 * z @ z + jnp.log(jnp.diag(L)).sum() + 0.5 * len(z) * jnp.log(2 * jnp.pi)


def gaussian(data):
    best = so.minimize(
        lambda p: [np.asarray(v) for v in plain(jnp.asarray(p), data)],
        START[WATER],
        jac=True,
        method="L-BFGS-B",
        bounds=BOX,
    )
    p = jnp.asarray(best.x)
    K = prior(p, data.where)
    S = jnp.linalg.solve(jnp.eye(len(K)) + K / jnp.exp(2 * p[4]), K)
    return p, -float(best.fun), p[0] + S @ (data.y - p[0]) / jnp.exp(2 * p[4]), S


def onto(p, data, f, S, new):
    """The mean and the standard deviation of the water at new places."""
    cross = kernel(p, data.where, new)
    B = jnp.linalg.solve(prior(p, data.where), cross)
    return p[0] + B.T @ (f - p[0]), jnp.sqrt(
        jnp.exp(2 * p[1]) - (cross * B).sum(0) + (B * (S @ B)).sum(0)
    )


def judged(p, data, f, S, casts, buoys):
    """How far the map is from the water that casts and buoys measured."""
    m, s = map(np.asarray, onto(p, data, f, S, casts.where))
    off = m - casts.y
    out = dict(
        cast=float(np.sqrt((off**2).mean())),
        cast_mean=float(off.mean()),
        inside=float((abs(off) < 1.96 * s).mean()),
    )
    m = np.asarray(onto(p, data, f, S, buoys.where)[0])
    places = np.unique(
        np.asarray(buoys.where)[:, :2].round(0), axis=0, return_inverse=True
    )[1]
    out["buoys"] = [
        dict(
            n=int((places == k).sum()),
            east=float(buoys.where[places == k, 0].mean()),
            north=float(buoys.where[places == k, 1].mean()),
            measured=float(buoys.y[places == k].mean()),
            said=float(m[places == k].mean()),
        )
        for k in np.unique(places)
    ]
    out["buoy"] = float(
        np.sqrt(np.mean([(b["measured"] - b["said"]) ** 2 for b in out["buoys"]]))
    )
    return out


if __name__ == "__main__":
    ships, casts, buoys = (jax.tree.map(jnp.asarray, d) for d in water())
    starts = [
        climb(WATER, ships, start)
        for start in (
            START[WATER],
            START[WATER] + np.array([2, 0.7, 1, 1, -1]),
            START[WATER] - np.array([2, 0.7, 1, 1, -0.5]),
        )
    ]
    p, value, f = max(starts, key=lambda s: s[1])
    K, mean, extra, n = prior(p, ships.where), p[0], p[4], len(ships.y)
    out = dict(
        n=n,
        casts=len(casts.y),
        p=np.asarray(p).tolist(),
        **named(p),
        evidence=value,
        starts=[s[1] for s in starts],
        paths={},
    )
    for how in ("true", "gauss", "fisher"):
        for rate in (1.0, 0.5, 0.3):
            path, _, g = walk(WATER, K, mean, ships, extra, rate, how, most=300)
            out["paths"][f"{how}_{rate}"] = dict(
                height=path[:, 0].tolist(),
                move=path[:, 1].tolist(),
                off=float(abs(g - f).max()),
            )
        _, g, k, trials = top(WATER, K, mean, ships, extra, how)
        out["paths"][f"{how}_halved"] = dict(
            steps=int(k), trials=int(trials), off=float(abs(g - f).max())
        )
    print(
        {
            k: (len(v.get("move", [])) - 1, v.get("steps"), v["off"])
            for k, v in out["paths"].items()
        },
        flush=True,
    )
    # one summit from sixty starts, fields drawn from a prior that is half as wide again
    L = jnp.linalg.cholesky(K)
    tops = []
    for i in range(60):
        a = cho_solve((L, True), 1.5 * (L @ jax.random.normal(jax.random.key(i), (n,))))
        a, g, _, _ = top(WATER, K, mean, ships, extra, "gauss", a)
        tops.append(float(height(WATER, a, g, mean, ships, extra)))
    out["tops"] = [min(tops), max(tops)]

    slope, true = WATER.slopes(ships.y, f, ships.known, extra)
    curves = dict(
        true=true,
        floor=jnp.maximum(true, FLOOR),
        gauss=WATER.slopes(ships.y, f, ships.known, extra, "gauss")[1],
        fisher=WATER.slopes(ships.y, f, ships.known, extra, "fisher")[1],
    )
    covs = {
        name: jnp.linalg.solve(jnp.eye(n) + K * lam, K) for name, lam in curves.items()
    }
    volume = {
        name: -0.5 * float(jnp.linalg.slogdet(jnp.eye(n) + K * lam)[1])
        for name, lam in curves.items()
    }
    out["negative"], out["lowest"] = int((true < 0).sum()), float(true.min())
    out["evidences"] = {name: value - volume["true"] + v for name, v in volume.items()}
    nat, lam, mp, Sp, rounds = smooth(WATER, K, mean, ships, extra)
    _, le, me, Se, rounds_ep = smooth(WATER, K, mean, ships, extra, ep=True)
    out["rounds"] = dict(
        averaged=int(rounds),
        averaged_floor=int((lam < 2 * FLOOR).sum()),
        moments=int(rounds_ep),
        moments_floor=int((le < 2 * FLOOR).sum()),
    )
    draws = np.asarray(jax.jit(true_draws)(jax.random.key(SEED), p, ships))
    out["fresh"] = min(effective_draws(draws[:, j]) for j in range(0, n, 20))
    m, C = draws.mean(0), np.cov(draws.T)
    sd = np.sqrt(np.diag(C))
    ways = {name: (f, S) for name, S in covs.items()} | dict(
        averaged=(mp, Sp), moments=(me, Se)
    )
    out["against"] = {}
    for name, (mid, S) in ways.items():
        ratio, off = np.sqrt(np.asarray(jnp.diag(S))) / sd, np.asarray(mid) - m
        out["against"][name] = dict(
            rms=float(np.sqrt((off**2).mean())),
            worst=float(abs(off).max()),
            sd=float(ratio.mean()),
            sd_low=float(ratio.min()),
            sd_high=float(ratio.max()),
        )
    print(
        json.dumps(out["against"], indent=1),
        out["evidences"],
        out["rounds"],
        out["fresh"],
        out["negative"],
        flush=True,
    )

    q, other, fg, Sg = gaussian(ships)
    out["gaussian"] = dict(
        p=np.asarray(q).tolist(),
        **named(q),
        evidence=other,
        **judged(q, ships, fg, Sg, casts, buoys),
    )
    out["student"] = {
        name: judged(p, ships, *ways[name], casts, buoys)
        for name in ("true", "averaged")
    } | dict(exact=judged(p, ships, jnp.asarray(m), jnp.asarray(C), casts, buoys))
    raw = np.asarray(ships.y)
    out["raw"] = dict(
        mean=float(raw.mean()),
        low=float(raw.min()),
        high=float(raw.max()),
        odd=int((abs(raw - 7) > 10).sum()),
    )
    print(json.dumps({k: out[k] for k in ("gaussian", "student", "raw")}, indent=1))
    (HERE / "fits/ships.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/ships.npz",
        mode=f,
        laplace_sd=jnp.sqrt(jnp.diag(covs["true"])),
        averaged=mp,
        averaged_precision=lam,
        exact=m,
        exact_sd=sd,
        slope=slope,
        **{f"precision_{k}": v for k, v in curves.items() if k != "floor"},
        gaussian=fg,
    )
