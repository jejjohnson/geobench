"""7 June 2023, 2 pm in New York: the map, and three ways to its posterior against exact draws.

pixi run dvc repro reports/gp-smoke-day/dvc.yaml:maps
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from jax.scipy.stats import norm
from model import (
    HERE,
    SEED,
    cavity,
    climb,
    exact,
    flat,
    full,
    kernel,
    likelihood,
    moments,
    named,
    prior,
    regression,
    reports,
    sweep,
    top,
    true_evidence,
    yes_no,
)

from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HOUR = CONFIG["hour"]  # 7 June, 18 UTC
LINE = np.log(CONFIG["line"])
NEAR = CONFIG["near"]  # km from a station
CHAINS = CONFIG["chains"]
TILE = 0.2  # degrees
RATES = CONFIG["rates"]


def laplace_type(L, p, data, m, nat, lam):
    """The formula of Laplace's evidence at the mean and with the sites of EP: what pyrox reports by default."""
    whole = regression(L, p[0], nat, lam)[2]
    return float(whole + (likelihood(data, m, p)[0] - nat * m + 0.5 * lam * m**2).sum())


def walk(L, p, data, end, rounds=60):
    """How far the mean still is from the end, after each round of each rule."""
    n, out = len(end), {}
    for rate in RATES:
        nat, lam, path = jnp.zeros(n), jnp.zeros(n), []
        for _ in range(rounds):
            m = regression(L, p[0], nat, lam)[0]
            path.append(float(abs(m - end).max()))
            nat, lam, *_ = moments(
                L, p, data, rate, most=1, tol=0.0, start=(nat, lam), careful=False
            )
        out[f"together_{rate}"] = path
    state, path = (p[0] * jnp.ones(n), L @ L.T, jnp.zeros(n), jnp.zeros(n)), []
    for _ in range(rounds):
        path.append(float(abs(state[0] - end).max()))
        *state, _ = sweep(*state, p, data)
    out["one_by_one"] = path
    return out


def places(r):
    """Cells on land within reach of a station: lat, lon and km²."""
    with np.load(HERE / "data/places.npz") as file:
        land = file["land"]
    km, mine = flat(land[:, 0], land[:, 1]), flat(r.lat, r.lon)
    far = np.sqrt(((km[:, None] - mine[None]) ** 2).sum(2)).min(1)
    keep = far < NEAR
    return land[keep], km[keep], (TILE * 111.2) ** 2 * np.cos(np.radians(land[keep, 0]))


def study(name, data, p, key):
    """One kind of reading: the Gaussians, the draws, and what they say at the stations."""
    data, n = jax.tree.map(jnp.asarray, data), len(data.low)
    L = jnp.linalg.cholesky(prior(p, data.where))
    nat, lam, m, S, value, rounds, _ = moments(L, p, data)
    f, C, summit, steps, bend = top(L, p, data)
    chains = np.stack(
        [
            np.asarray(exact(one, p, m, S, nat, lam, data)[0])
            for one in jax.random.split(key, CHAINS)
        ]
    )
    draws = chains.reshape(-1, n)
    mean, sd = draws.mean(0), draws.std(0)
    mc, vc = cavity(m, jnp.diag(S), nat, lam)
    ways = dict(laplace=(f, C), ep=(m, S))
    judge, judge_error = true_evidence(jax.random.fold_in(key, 1), p, data)
    out = dict(
        p=np.asarray(p).tolist(),
        **named(p),
        rounds=int(rounds),
        steps=int(steps),
        rhat=float(
            np.sqrt(1 + chains.mean(1).var(0, ddof=1) / chains.var(1).mean(0)).max()
        ),
        fresh=float(
            sum(min(effective_draws(c[:, j]) for j in range(0, n, 25)) for c in chains)
        ),
    )
    out["evidence"] = dict(
        ep=float(value),
        laplace=float(summit),
        laplace_type=laplace_type(L, p, data, m, nat, lam),
        exact=float(judge),
        error=judge_error,
    )
    out["path"] = walk(L, p, data, m)
    arrays = dict(
        exact=mean,
        exact_sd=sd,
        skew=((draws - mean) ** 3).mean(0) / sd**3,
        exact_low=(draws < LINE).mean(0),
        precision=lam,
        information=nat,
        cavity=mc,
        cavity_sd=jnp.sqrt(vc),
        bend=bend,
    )
    out["against"] = {}
    open_, low = np.isinf(np.asarray(data.high)), np.isinf(np.asarray(data.low))
    for way, (middle, cov) in ways.items():
        s = jnp.sqrt(jnp.diag(cov))
        chance = norm.cdf((LINE - middle) / s)
        off, ratio = np.asarray(middle) - mean, np.asarray(s) / sd
        apart = abs(np.asarray(chance) - arrays["exact_low"])
        out["against"][way] = dict(
            rms=float(np.sqrt((off**2).mean())),
            worst=float(abs(off).max()),
            open=float(off[open_].mean()),
            other=float(off[~open_ & ~low].mean()) if (~open_ & ~low).any() else None,
            low=float(off[low].mean()) if low.any() else None,
            sd=float(ratio.mean()),
            sd_low=float(ratio.min()),
            sd_high=float(ratio.max()),
            chance=float(apart.mean()),
            chance_worst=float(apart.max()),
        )
        arrays |= {way: middle, f"{way}_sd": s, f"{way}_low": chance}
    print(
        name,
        json.dumps({k: v for k, v in out.items() if k != "path"}, indent=1),
        flush=True,
    )
    return out, arrays, L, draws, ways


def onto(p, where, L, draws, ways, km, area, key):
    """The field at the cells: medians, the chance of less than 3 miles, and the km² below 3 miles in each draw."""
    new = jnp.asarray(km)
    A = cho_solve((L, True), kernel(p, where, new))
    root = jnp.linalg.cholesky(
        kernel(p, new, new) - kernel(p, new, where) @ A + 1e-6 * jnp.eye(len(km))
    )
    a, b = jax.random.split(key)
    noise = jax.random.normal(a, (len(draws), len(km))) @ root.T
    plain = jax.random.normal(b, draws.shape)
    say, out = {}, {}
    for way, v in (
        dict(exact=jnp.asarray(draws))
        | {
            w: m + plain @ jnp.linalg.cholesky(S + 1e-10 * jnp.eye(len(m))).T
            for w, (m, S) in ways.items()
        }
    ).items():
        f = p[0] + (v - p[0]) @ A + noise
        below = np.asarray((f < LINE) @ area)
        out[f"middle_{way}"], out[f"low_{way}"], out[f"area_{way}"] = (
            np.asarray(jnp.median(f, 0)),
            np.asarray((f < LINE).mean(0)),
            below,
        )
        say[way] = dict(
            middle=float(np.median(below)),
            mean=float(below.mean()),
            low=float(np.quantile(below, 0.025)),
            high=float(np.quantile(below, 0.975)),
        )
    return say, out


def along(data, p, which, grid, judged, key):
    """Four numbers for log p(y) along one setting, the others fixed."""
    data, out = jax.tree.map(jnp.asarray, data), []
    for i, v in enumerate(grid):
        q = p.at[which].set(np.log(v))
        L = jnp.linalg.cholesky(prior(q, data.where))
        nat, lam, m, _, value, _, moved = moments(L, q, data, 0.7, most=400, tol=1e-7)
        row = dict(
            at=float(v),
            ep=float(value),
            moved=float(moved),
            laplace=float(top(L, q, data)[2]),
            laplace_type=laplace_type(L, q, data, m, nat, lam),
        )
        if i in judged:
            row["exact"], row["error"] = (
                float(x) for x in true_evidence(jax.random.fold_in(key, i), q, data)
            )
        out.append(row)
    return out


if __name__ == "__main__":
    r = reports(HOUR)
    keys = jax.random.split(jax.random.key(SEED), 8)
    p, _ = climb(full(r), "ep")
    q, _ = climb(yes_no(r), "ep", start=np.asarray(p), free=(0, 1, 2))
    own = {
        k: climb(d, "laplace", start=np.asarray(s), free=free)
        for k, d, s, free in (
            ("full", full(r), p, (0, 1, 2, 3)),
            ("yes_no", yes_no(r), p, (0, 1, 2)),
        )
    }
    out = dict(
        hour=HOUR,
        n=len(r.miles),
        open=int(np.isinf(r.high).sum()),
        low=int((r.miles < 3).sum()),
        laplace_own={k: dict(evidence=v, **named(s)) for k, (s, v) in own.items()},
    )
    land, km, area = places(r)
    out["area"], out["cells"] = float(area.sum()), len(area)
    arrays = dict(
        name=r.name,
        lat=r.lat,
        lon=r.lon,
        miles=r.miles,
        low=r.low,
        high=r.high,
        land=land,
    )
    for i, (name, data, s) in enumerate(
        (("full", full(r), p), ("yes_no", yes_no(r), q))
    ):
        out[name], mine, L, draws, ways = study(name, data, s, keys[i])
        where = jnp.asarray(data.where)
        out[name]["area"], more = onto(s, where, L, draws, ways, km, area, keys[2 + i])
        print(out[name]["area"], flush=True)
        arrays |= {f"{name}_{k}": v for k, v in (mine | more).items()}
    grids = dict(
        full_sigma=(full(r), p, 3, np.geomspace(0.03, 1.2, 25)),
        full_size=(full(r), p, 1, np.geomspace(0.3, 6, 25)),
        yes_no_size=(yes_no(r), q, 1, np.geomspace(0.3, 12, 25)),
    )
    out["along"] = {
        k: along(*v, range(0, 25, 3), keys[4 + i])
        for i, (k, v) in enumerate(grids.items())
    }
    print(json.dumps(out["along"]), flush=True)
    (HERE / "fits/maps.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/maps.npz", **{k: np.asarray(v) for k, v in arrays.items()}
    )
