"""The fits of tutorial 12.2: 110 stations as members of a group, and how much the group decides."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from group import MODELS, Sampler, in_two
from laplace import evidence, group_of
from network import (
    ALONE,
    HERE,
    Group,
    alone,
    apart,
    climb_all,
    coastal,
    curves,
    level,
    log_likelihood,
    stations,
    told,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAMES = ("location", "relative", "shape")
likely = jax.jit(jax.vmap(log_likelihood))


def shrink(y, group, name, axis):
    """For each spread of one number: the best centre, the evidence, the most plausible value at each station, and the log density of everything at once at its top."""
    low, high, many = axis
    i, out = NAMES.index(name), []
    centre, spread = group
    start = climb_all(y, Group(jnp.asarray(centre), jnp.asarray(spread)))[0]
    for s in np.geomspace(low, high, int(many)):
        now = np.tile(
            np.r_[centre, np.log(np.r_[spread[:i], s, spread[i + 1 :]])],
            (CONFIG["tried"], 1),
        )
        now[:, i] += np.linspace(-1, 1, CONFIG["tried"]) * CONFIG["around"][name]
        found = evidence(now, y, np.arange(3), start)
        if found.argmax() in (0, len(now) - 1):
            raise ValueError(f"the best centre of {name} is further off, at {s:.3f}")
        best = now[found.argmax()]
        here = Group(jnp.asarray(best[:3]), jnp.asarray(np.exp(best[3:])))
        v = climb_all(y, here)[0]
        # the density of everything at once, at its top: it has no end as the spread goes to zero
        off = (v - here.centre) / here.spread
        spike = (
            likely(v, y).sum()
            - 0.5 * (off**2).sum()
            - len(v) * jnp.log(here.spread).sum()
        )
        out.append(
            [
                float(s),
                float(best[i]),
                float(found.max()),
                float(spike),
                np.asarray(v[:, i]).tolist(),
            ]
        )
    return out


if __name__ == "__main__":
    where, years, y = stations()
    seed, names = CONFIG["seed"], where.name.tolist()
    by_itself = alone(y, seed)
    out = dict(
        years=years.tolist(),
        name=names,
        count=where.years.tolist(),
        coastal=coastal(where).tolist(),
        **{k: where[k].tolist() for k in ("lat", "lon")},
        alone=dict(
            level=told(level(by_itself)).tolist(),
            numbers=told(by_itself).tolist(),
            curves=curves(by_itself),
        ),
        groups={},
    )
    sampler = Sampler(len(y))
    for name in MODELS:
        start = time.time()
        centre, spread, v, failed, rhat = sampler(y, name, seed)
        out["groups"][name] = dict(
            centre=told(centre).tolist(),
            spread=told(spread).tolist(),
            level=told(level(v)).tolist(),
            numbers=told(v).tolist(),
            curves=curves(v),
            failed=failed,
            rhat=rhat,
            seconds=time.time() - start,
        )
        print(
            name,
            np.round(told(centre), 3).tolist(),
            np.round(told(spread), 3).tolist(),
            "diverged",
            failed,
            "R-hat",
            round(rhat, 3),
            round(time.time() - start),
        )
        if name == "pooled":
            best = np.median(centre, 0), np.median(spread, 0)
            corr = np.corrcoef(v.mean(0).T)
            print("the numbers of the stations go together", np.round(corr, 2).tolist())

    # the coast of the Mediterranean and the rest, as two groups
    near = coastal(where)
    v, parts = in_two([Sampler(near.sum()), Sampler((~near).sum())], y, near, seed)
    two = {
        k: dict(
            centre=told(q.centre).tolist(),
            spread=told(q.spread).tolist(),
            failed=q.failed,
            rhat=q.rhat,
        )
        for k, q in zip(("coast", "rest"), parts, strict=True)
    }
    print(two)
    out["groups"]["two"] = two | dict(
        level=told(level(v)).tolist(), numbers=told(v).tolist(), curves=curves(v)
    )

    start = time.time()
    group, worth = group_of(y, seed, MODELS["pooled"])
    out["laplace"] = dict(
        centre=told(group.centre).tolist(),
        spread=told(group.spread).tolist(),
        seconds=time.time() - start,
        worth=worth,
    )
    print(
        "laplace", np.round(told(group.spread), 3).tolist(), out["laplace"]["seconds"]
    )

    out["dial"] = {k: shrink(jnp.asarray(y), best, k, CONFIG["dial"][k]) for k in NAMES}
    for k, rows in out["dial"].items():
        print(
            k,
            [
                (
                    round(r[0], 3),
                    round(r[1], 2),
                    round(r[2] - max(q[2] for q in rows), 1),
                    round(r[3]),
                )
                for r in rows
            ],
        )

    # do stations that share their storms count as many? Whole years drawn again, against each station's own years
    rng = np.random.default_rng(seed)
    top = lambda y: np.asarray(climb_all(jnp.asarray(y), ALONE)[0]).mean(0)
    shared, own = [], []
    for _ in range(CONFIG["redrawn"]):
        shared.append(top(y[:, rng.integers(0, y.shape[1], y.shape[1])]))
        own.append(top(np.take_along_axis(y, rng.integers(0, y.shape[1], y.shape), 1)))
    out["storms"] = dict(shared=np.std(shared, 0).tolist(), own=np.std(own, 0).tolist())
    ranks = pd.DataFrame(y.T).corr("spearman", CONFIG["common"]).to_numpy()
    away = apart(where.lat, where.lon)
    ends = CONFIG["distances"]
    out["storms"]["alike"] = [
        [low, high, float(np.nanmean(ranks[(away > low) & (away <= high)]))]
        for low, high in zip(ends, ends[1:])
    ]
    # does the wettest day move with the years?
    seen = np.isfinite(y)
    slopes = [
        100 * np.polyfit(years[k] / 10, np.log(q[k]), 1)[0] for q, k in zip(y, seen)
    ]
    out["trend"] = [float(np.mean(slopes)), float(np.std(slopes))]
    print(out["storms"], "trend, % in ten years", out["trend"])
    a, b = np.array(out["alone"]["level"]), np.array(out["groups"]["pooled"]["level"])
    out["wide"] = {
        k: float(np.median(q[:, 2] / q[:, 1])) for k, q in (("alone", a), ("pooled", b))
    }
    print("upper over lower end", out["wide"])
    move = pd.DataFrame(
        dict(alone=a[:, 0], pooled=b[:, 0], n=where.years.to_numpy()), names
    )
    print(
        move.assign(ratio=move.pooled / move.alone)
        .sort_values("ratio")
        .round(2)
        .iloc[[*range(6), *range(-6, 0)]]
    )
    (HERE / "fits/pooling.json").write_text(json.dumps(out))
