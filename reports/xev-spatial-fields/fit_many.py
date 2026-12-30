"""The numbers of tutorial 13.6: all 706 rain gauges as teachers, with the exact fields, with random waves and with bumps round a few places. What each costs, and what the many short records buy."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from fields import HERE, Votes, ball, constant, dials, learn, sheet, solve as exact
from many import bumps, solve, tell, thin_heights, waves
from network import alone
from rain import gauges, judged, stations, votes_of

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BASES = dict(waves=waves, bumps=bumps)


def all_told(t, sheet, X, F, votes, Z, G):
    """The exact answer at Z: middle and spread of each number's smooth part. Bumps round every station are exact at the stations, and FITC gives the rest its own variance."""
    return tell(t, sheet, bumps(len(X), X, CONFIG["seed"]), X, F, votes, Z, G)


def clock(ask, *asked):
    """Seconds of one call, the middle of a few, without the compiling."""
    return median_seconds(lambda: jax.block_until_ready(ask(*asked)), fewest=CONFIG["times"], at_least=0.0)


def scored(fit, basis, y, folds, teach):
    """Every record scored by a map that its votes are left out of: a fold at a time. The dials are those of `fit`, which has seen all records. `teach`: the stations that may teach."""
    rng = np.random.default_rng(CONFIG["seed"])
    c = np.cumsum(fit.weight)
    points = (np.arange(CONFIG["dials"]) + 0.5) / CONFIG["dials"]
    T = fit.t[np.minimum(np.searchsorted(c / c[-1], points), len(c) - 1)]
    nats, chance = (np.full(y.shape, np.nan) for _ in range(2))
    for k in np.unique(folds):
        left = folds == k
        votes = fit.votes.without(left | ~teach)
        votes = Votes(*(jnp.asarray(v) for v in votes))
        draws = []
        for t in T:
            m, s = tell(jnp.asarray(t), fit.sheet, basis, fit.X, fit.F, votes, fit.X[left], fit.F[left], True)
            draws.append(m + s * rng.standard_normal((CONFIG["each"], *m.shape)))
        nats[left], chance[left] = judged(np.concatenate(draws), y[left])
    return nats, chance


def bells(y, names):
    """For records of a few lengths: what they say about each number, by itself, and the bell curve that stands for it."""
    years = np.isfinite(y).sum(1)
    out = []
    for n in CONFIG["lengths"]:
        i = int(np.abs(years - n).argmin())
        draws = alone(y[i : i + 1], CONFIG["seed"], many=CONFIG["fine"])[:, 0]
        rows = []
        for v in draws.T:
            m, s = v.mean(), v.std()
            dens, edges = np.histogram(v, CONFIG["bins"], (m - 4 * s, m + 4 * s), density=True)
            rows.append(dict(middle=float(m), spread=float(s), density=(dens * s).round(4).tolist()))
        out.append(dict(name=names[i], years=int(years[i]), numbers=rows))
    return out


if __name__ == "__main__":
    (long, _, y), (short, tops) = stations(), gauges()
    both = pd.concat([long, short])
    y = np.concatenate([y, tops])
    old = np.arange(len(y)) < len(long)
    X, F = jnp.asarray(ball(both.lat, both.lon)), jnp.asarray(constant(len(y)))
    votes = Votes(*(jnp.asarray(v) for v in votes_of(y, seed=CONFIG["seed"])))
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    C = jnp.asarray(ball(cells["lat"], cells["lon"]))
    G = jnp.asarray(constant(len(C)))
    model = sheet("rain", [1, 1, 1])

    # the dials, with bumps, and the exact evidence at a few of them
    basis = bumps(CONFIG["bumps"], X, CONFIG["seed"])
    start = time.perf_counter()
    fit = learn(votes, X, model, last=CONFIG["last"], ask=thin_heights(basis), seed=CONFIG["seed"])
    seconds = time.perf_counter() - start
    print("dials", round(seconds), round(fit.worth()), json.dumps(fit.told()), flush=True)
    t = jnp.asarray(fit.weight @ fit.t)
    truth = float(exact(t, model, X, F, votes)[0])
    middle, sure = all_told(t, model, X, F, votes, C, G)

    # more and more shapes: how far is the evidence, and how far the map?
    ladder = {k: [] for k in BASES}
    for kind, make in BASES.items():
        for m in CONFIG["shapes"]:
            if kind == "bumps" and m > len(X):
                continue  # there are no more places
            for seed in range(CONFIG["seeds"]):
                b = make(m, X, seed)
                fits = float(solve(t, model, b, X, F, votes)[0])
                a, s = tell(t, model, b, X, F, votes, C, G)
                off = np.asarray(jnp.sqrt((((a - middle) / sure) ** 2).mean(0)))
                ladder[kind].append(dict(shapes=m, seed=seed, fits=fits - truth, off=off.tolist(), sure=np.asarray(jnp.median(s / sure, 0)).tolist()))
        print(kind, [(r["shapes"], round(r["fits"], 2), np.round(r["off"], 2).tolist(), np.round(r["sure"], 2).tolist()) for r in ladder[kind] if r["seed"] == 0], flush=True)

    # made-up networks: what one look at the dials costs
    rng = np.random.default_rng(CONFIG["seed"])
    costs, near = [], CONFIG["near"]
    for n in CONFIG["networks"]:
        pick = rng.integers(len(C), size=n)
        some = rng.integers(len(y), size=n)
        at = jnp.asarray(ball(cells["lat"][pick] + rng.uniform(-near, near, n), cells["lon"][pick] + rng.uniform(-near, near, n)))
        v, one = Votes(votes.A[some], votes.h[some]), jnp.ones((n, 1))
        row = dict(stations=n)
        for kind, make in BASES.items():
            row[kind] = clock(lambda b: solve(t, model, b, at, one, v)[0], make(CONFIG["shown"], at, CONFIG["seed"]))
        if n <= CONFIG["largest"]:
            row["exact"] = clock(jax.jit(lambda t: exact(t, model, at, one, v)[0]), t)
        costs.append(row)
        print(row, flush=True)

    # what do the short records buy? The same gauges, told by the long records alone and by all others
    folds = np.random.default_rng(CONFIG["seed"]).permutation(len(y)) % CONFIG["folds"]
    tests, new = {}, ~old
    for name, teach in dict(long=old, all=old | True).items():
        nats, chance = scored(fit, basis, y, folds, teach)
        seen = np.isfinite(nats[new])
        tests[name] = dict(
            nats=float(nats[new][seen].mean()),
            passed={str(r): float(100 * (chance[new][seen] < r).mean()) for r in CONFIG["rare"]},
        )
        print(name, tests[name], flush=True)
    maps = dict(all=(middle, sure), long=tell(t, model, basis, X, F, votes.without(new), C, G))
    few = {f"{k}{m}": BASES[k](m, X, CONFIG["seed"]) for k in BASES for m in CONFIG["drawn"]}
    maps |= {k: tell(t, model, b, X, F, votes, C, G) for k, b in few.items()}
    flat = lambda pair: np.stack([np.asarray(pair[0]), np.asarray(pair[1])], -1).astype("f4")

    out = dict(
        bells=bells(y, list(both.name)),
        stations=len(y),
        years=int(np.isfinite(y).sum()),
        long=int(old.sum()),
        seconds=seconds,
        worth=fit.worth(),
        told=fit.told(),
        dials=np.asarray(jnp.stack(dials(t, model))).tolist(),
        evidence=truth,
        ladder=ladder,
        costs=costs,
        tests=tests,
        chosen={str(m): np.asarray(bumps(m, X, CONFIG["seed"]).landmarks).round(2).tolist() for m in CONFIG["drawn"]},
        sure={k: np.asarray(jnp.median(v[1], 0)).tolist() for k, v in maps.items()},
    )
    (HERE / "fits/many.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/many.npz", **{k: flat(v) for k, v in maps.items()})
