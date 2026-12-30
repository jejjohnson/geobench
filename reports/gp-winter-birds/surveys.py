"""Every bird on every cruise with enough of them: how each way to the mode does, and how far its Gaussian is from the truth.

    pixi run dvc repro reports/gp-winter-birds/dvc.yaml:surveys

A survey is one kind of bird on one cruise, with at least 100 transects and birds in at least 40 of them. Each gets the
settings with the highest Laplace evidence. Then Newton climbs with four fixed lengths of its steps, and with halved
steps, and Laplace, posterior linearisation and expectation propagation are compared with exact draws.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    BIRDS,
    HERE,
    KINDS,
    NODES,
    SEED,
    WEIGHTS,
    birds,
    climb,
    exact,
    named,
    prior,
    smooth,
    spread,
    top,
    walk,
)

from geobench.tutorials.runs import effective_draws, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LEAST, WITH = CONFIG["least"], CONFIG["with"]
MOST = CONFIG["most"]  # steps of a fixed length
AREA = CONFIG["area"]  # km² of a typical transect


def all_surveys():
    with np.load(HERE / "data/transects.npz") as file:
        cruises, numbers = np.unique(file["cruise"], return_counts=True)
        return [
            (int(c), kind)
            for c, n in zip(cruises, numbers, strict=True)
            if n >= LEAST
            for kind in KINDS
            if (file[kind][file["cruise"] == c] > 0).sum() >= WITH
        ]


def none(mean, sd, alpha):
    """The chance that a typical transect sees no bird."""
    f = np.asarray(mean)[:, None] + np.asarray(sd)[:, None] * NODES
    return ((1 + AREA * np.exp(f) / alpha) ** -alpha) @ WEIGHTS


def one(cruise, kind):
    data = jax.tree.map(jnp.asarray, birds(cruise, kind))
    p, value, f = climb(BIRDS, data)
    K, mean, extra = prior(p, data.where), p[0], p[4]
    steps = {}
    for name, rate, how in (
        ("full", 1.0, "true"),
        ("half", 0.5, "true"),
        ("fifth", 0.2, "true"),
        ("fisher", 1.0, "fisher"),
    ):
        path, _, g = walk(BIRDS, K, mean, data, extra, rate, how, most=MOST)
        there = bool(np.isfinite(path[-1]).all() and abs(g - f).max() < 1e-3)
        steps[name] = len(path) - 1 if there else 0
    for name, how in (("halved", "true"), ("fisher_halved", "fisher")):
        _, g, k, trials = top(BIRDS, K, mean, data, extra, how)
        steps[name], steps[f"{name}_trials"] = (
            (int(k) if float(abs(g - f).max()) < 1e-3 else 0),
            int(trials),
        )
    S = spread(BIRDS, K, f, data, extra)
    draws = np.asarray(exact(BIRDS, jax.random.key(SEED), f, S, data, extra, keep=2000))
    m, sd = draws.mean(0), draws.std(0)
    alpha = float(np.exp(extra))
    empty = ((1 + AREA * np.exp(draws) / alpha) ** -alpha).mean(0)
    out = {}
    _, _, mp, Sp, _ = smooth(BIRDS, K, mean, data, extra)
    _, _, me, Se, _ = smooth(BIRDS, K, mean, data, extra, ep=True)
    for name, middle, cov in (
        ("laplace", f, S),
        ("averaged", mp, Sp),
        ("moments", me, Se),
    ):
        s = np.sqrt(np.asarray(jnp.diag(cov)))
        off = np.asarray(middle) - m
        chance = abs(none(middle, s, alpha) - empty)
        out[name] = dict(
            mean=float(off.mean()),
            worst=float(abs(off).max()),
            sd=float((s / sd).mean()),
            chance=float(chance.mean()),
            chance_worst=float(chance.max()),
        )
    return dict(
        cruise=cruise,
        kind=kind,
        n=len(data.y),
        seen=int((data.y > 0).sum()),
        evidence=value,
        **named(p),
        p=np.asarray(p).tolist(),
        steps=steps,
        fresh=min(effective_draws(draws[:, k]) for k in range(0, len(m), 25)),
        against=out,
    )


if __name__ == "__main__":
    rows = run_jobs(one, all_surveys(), tasks_per_process=8)
    (HERE / "fits/surveys.json").write_text(json.dumps(rows, indent=1))
    fine = [r for r in rows if r["fresh"] > 100]
    print(len(rows), "surveys;", len(fine), "with more than 100 independent draws")
    for name in ("full", "half", "fifth", "fisher", "halved", "fisher_halved"):
        k = np.array([r["steps"][name] for r in rows])
        print(name, "fails", int((k == 0).sum()), "median steps", np.median(k[k > 0]))
