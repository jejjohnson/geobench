"""The tests of tutorial 10.4: years that are hidden at some of the stations, and made-up networks whose climate we know."""

import json
from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import gev_icdf, gev_mean
from region import (
    CONFIG as REGION,
    MODELS,
    climb,
    data,
    evidence,
    lifts,
    paths,
    pictures,
    ready,
    seen_by,
    settle,
    split,
    unpack,
)
from walk import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ROUNDS = REGION["rounds"]


def judged(y, years, model, fold):
    """Hide the later years at every third station, fit the rest, and see what the model says about the hidden ones."""
    here = np.arange(y.shape[1]) % CONFIG["folds"] == fold
    gone = np.isfinite(y) & here & (years >= CONFIG["hidden_from"])[:, None]
    rest = np.where(gone, np.nan, y)
    s = unpack(jnp.asarray(climb(rest, model)))
    y_all, seen_all, _ = ready(y)
    y_rest, seen, base = ready(rest)
    sites, _ = settle(s, y_rest, seen, base, ROUNDS)
    full, _ = settle(s, y_all, seen_all, base, ROUNDS)
    # log p(hidden | rest) = log p(all) - log p(rest)
    score = evidence(s, full, y_all, seen_all, base)
    score = score - evidence(s, sites, y_rest, seen, base)
    mean, var = (np.asarray(m) for m in seen_by(paths(s, sites, base)))
    expected = mean + np.asarray(gev_mean(0.0, s.scale, s.shape))
    at = np.flatnonzero(gone.any(0))
    return dict(
        model=model,
        stations=at.tolist(),
        years=int(gone.sum()),
        score=float(score),
        off=[float((expected - y)[gone[:, i], i].mean()) for i in at],
        single=((expected - y)[gone] ** 2).tolist(),
        expected=expected[:, at].T.tolist(),
        sd=np.sqrt(var[:, at]).T.tolist(),
    )


def invented(s, base, seen, rng):
    """A network from the model: the place and the return level of each station in each year, and maxima with the gaps of the real one."""
    years, n = seen.shape
    climate = np.cumsum(np.r_[0, rng.normal(0, s.step, years - 1)])
    first = np.zeros((1, n))
    own = np.cumsum(np.r_[first, rng.normal(0, s.own, (years - 1, n))], 0)
    place = np.asarray(base) + climate[:, None] + own
    luck = np.asarray(gev_icdf(rng.uniform(size=seen.shape), 0.0, s.scale, s.shape))
    y = place + rng.normal(0, s.summer, (years, 1)) + luck
    return place, place + np.asarray(lifts(s)), np.where(seen, y, np.nan)


def compared(truth, guess, at):
    """How far the middle is off, and how often the truth is inside 90 %, over the judged years."""
    low, middle, high = np.quantile(guess[:, at], (0.05, 0.5, 0.95), axis=0)
    return dict(
        off=(middle - truth[at]).tolist(),
        inside=((low < truth[at]) & (truth[at] < high)).tolist(),
    )


if __name__ == "__main__":
    where, years, y = data()
    out = dict(hidden=[], made_up=[], hidden_from=CONFIG["hidden_from"])
    asked = [(m, f) for m in MODELS for f in range(CONFIG["folds"])]
    with ThreadPoolExecutor(4) as pool:
        out["hidden"] = list(pool.map(lambda a: judged(y, years, *a), asked))
    for m in MODELS:
        rows = [r for r in out["hidden"] if r["model"] == m]
        off = np.concatenate([r["off"] for r in rows])
        single = np.concatenate([r["single"] for r in rows])
        print(
            m,
            "score",
            round(sum(r["score"] for r in rows), 1),
            "for",
            len(single),
            "years; a station's mean is off by",
            np.sqrt((off**2).mean()).round(2),
            "bias",
            off.mean().round(2),
            "a year by",
            np.sqrt(single.mean()).round(2),
        )

    y_, seen, base = ready(y)
    s = unpack(jnp.asarray(climb(y, "both")))
    s = type(s)(*(np.asarray(v) for v in s))
    at = [int(np.flatnonzero(years == v)[0]) for v in CONFIG["judged"]]
    out["judged"] = CONFIG["judged"]
    rng = np.random.default_rng(CONFIG["seed"])
    networks = [
        invented(s, base, np.asarray(seen), rng) for _ in range(CONFIG["copies"])
    ]

    def tried(a):
        i, m = a
        place, level, top = networks[i]
        own = np.random.default_rng([CONFIG["seed"], i])
        guess = pictures(climb(top, m), top, own, i)
        region, apart = split(place[None])
        said, beyond = split(guess[0])
        return dict(
            model=m,
            region=compared(region[0], said, at),
            apart=compared(apart[0], beyond, at),
            place=compared(place, guess[0], at),
            level=compared(level, guess[1], at),
        )

    asked = [(i, m) for i in range(CONFIG["copies"]) for m in ("both", "alone")]
    with ThreadPoolExecutor(4) as pool:
        out["made_up"] = list(pool.map(tried, asked))
    for m in ("both", "alone"):
        for what in ("region", "apart", "place", "level"):
            rows = [r[what] for r in out["made_up"] if r["model"] == m]
            off = np.array([r["off"] for r in rows])
            inside = np.array([r["inside"] for r in rows])
            print(
                m,
                what,
                "off by",
                np.sqrt((off**2).mean()).round(2),
                "inside",
                inside.mean().round(3),
            )
    (HERE / "fits/region_tests.json").write_text(json.dumps(out))
