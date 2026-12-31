"""The numbers of tutorial 23.2: a GEV at every cell, and what the cells may share."""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from cube import HERE, YEARS
from every import OWN, SHAPES, allowed, draw, middle_of, score, table, weights
from network import ALONE, apart, law, level, log_likelihood, told
from pyrox_xtreme.primitives import gev_log_prob
from scipy.special import logsumexp
from together import redraw

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STEP = SHAPES[1] - SHAPES[0]


def loss(v, y):
    return 0.5 * (((v - ALONE.centre) / ALONE.spread) ** 2).sum() - log_likelihood(v, y)


@partial(jax.jit, static_argnames="halvings")
def newton(y, halvings):
    """Plain Newton for every cell at once. A step may be cut in half so many times, and the best length is taken. Without halvings every step is taken in full."""
    tries = 0.5 ** jnp.arange(halvings + 1)
    grad, bend = jax.grad(loss), jax.hessian(loss)

    def one(y):
        start = allowed(y, 0.0)

        def step(_, v):
            go = jnp.linalg.solve(bend(v, y), grad(v, y))
            tried = v - tries[:, None] * go
            if not halvings:
                return tried[0]
            tried = jnp.concatenate([tried, v[None]])
            found = jax.vmap(loss, (0, None))(tried, y)
            return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]

        v = jax.lax.fori_loop(0, CONFIG["steps"], step, start)
        size, turn = jnp.linalg.eigh(bend(v, y))
        slope = jnp.abs(turn.T @ grad(v, y)) / jnp.sqrt(jnp.abs(size))
        return v, jnp.where((size > 0).all(), slope.max(), jnp.inf)

    return jax.vmap(one)(y)


@jax.jit
def by_year(peak, y):
    """What each year says about each shape in each cell, when the other two numbers follow: (cell, shape, year), nats, and zero for a hidden year."""
    shape = jnp.broadcast_to(jnp.asarray(SHAPES)[:, None], (*peak.shape[:2], 1))
    v = jnp.concatenate([peak, shape], -1)[:, :, None]
    there = jnp.isfinite(y)[:, None]
    return jnp.where(there, gev_log_prob(jnp.where(there, y[:, None], 1.0), *law(v)), 0.0)


def listening(away, length):
    """How much each cell counts for each other one: (cell, cell)."""
    if length == 0:
        return np.eye(len(away))
    return np.exp(-0.5 * (away / length) ** 2) if np.isfinite(length) else np.ones_like(away)


def honest(total, each):
    """What a sum over cells that share their storms is worth, as a factor on its nats: near its top, the curvature over the sum of the squared slopes of the years.

    `total` is (cell, shape) and `each` (cell, shape, year). If the cells were strangers, the factor would be 1.
    """
    k = np.clip(total.argmax(-1), 1, len(SHAPES) - 2)
    c = np.arange(len(total))
    bend = -(total[c, k + 1] - 2 * total[c, k] + total[c, k - 1]) / STEP**2
    slope = (each[c, k + 1] - each[c, k - 1]) / (2 * STEP)  # (cell, year)
    slope = slope - slope.mean(-1, keepdims=True)
    return bend / (slope**2).sum(-1)


def believed(fits, years, w):
    """The weights over the shapes in each cell, when it listens to the others with weights `w`."""
    total = w @ fits.evidence
    if (w > 0).sum() == len(w):
        return weights(total + OWN), np.ones(len(w))
    each = np.tensordot(w, years, 1)
    worth = honest(total, each)
    return weights(worth[:, None] * total + OWN), worth


if __name__ == "__main__":
    kept = np.load(HERE / "fits/extract.npz")
    y = kept["rain"].T.astype(float)  # (cell, year), mm
    n = len(y)
    away = apart(kept["latitude"], kept["longitude"])
    out = dict(cells=n, shapes=SHAPES.tolist())

    # 1. how many cells are lost without a brake?
    out["newton"], state, ends = {}, [], []
    for h in CONFIG["halvings"]:
        v, slope = (np.asarray(a) for a in newton(jnp.asarray(y), h))
        lost = ~(slope < CONFIG["slope"])
        silent = lost & np.isfinite(v).all(1)
        out["newton"][h] = dict(lost=int(lost.sum()), silent=int(silent.sum()))
        state.append(lost + 1 * silent)  # 0 arrived, 1 no number, 2 a wrong one
        ends.append(v)
    best = v  # with all the halvings

    # 2. the table, and each cell with its own shape
    fits = table(y)
    years = np.asarray(by_year(jnp.asarray(fits.peak), jnp.asarray(y)))
    own = weights(fits.evidence + OWN)
    mean, sd = middle_of(own)
    # how different are the shapes really, if we take out the noise? A normal law of the shapes, each cell by itself
    centres, spreads = (np.linspace(*CONFIG[k]) for k in ("centres", "spreads"))
    bell = -0.5 * ((SHAPES - centres[:, None, None]) / spreads[:, None]) ** 2
    bell -= logsumexp(bell, axis=-1, keepdims=True)
    like = np.array([logsumexp(fits.evidence + q[:, None], axis=-1).sum(-1) for q in bell])
    i, j = np.unravel_index(like.argmax(), like.shape)
    out["own"] = dict(shape=told(mean).tolist(), sd=told(sd).tolist(), below=float((mean < 0).mean()), group=[float(centres[i]), float(spreads[j])], top=float(np.abs(best[:, 2] - SHAPES[(fits.evidence + OWN).argmax(1)]).max()))

    # 3. one shape for all: what it seems to be worth, and what it is worth
    total, each = fits.evidence.sum(0), years.sum(0)
    worth = honest(total[None], each[None])[0]
    fair = middle_of(weights(worth * total))
    top = np.clip(total.argmax(), 1, len(SHAPES) - 2)
    naive = [fair[0], STEP / np.sqrt(2 * total[top] - total[top - 1] - total[top + 1])]
    again = redraw(CONFIG["seed"], CONFIG["redrawn"])
    # years drawn again: the top of the curve moves, and the other two numbers follow to first order
    moved = total + (again - 1) @ each.T
    k = np.clip(moved.argmax(1), 1, len(SHAPES) - 2)
    a, b, c = (moved[np.arange(len(k)), k + d] for d in (-1, 0, 1))
    tops = SHAPES[k] + STEP * 0.5 * (a - c) / (a - 2 * b + c)
    out["shared"] = dict(naive=[float(x) for x in naive], fair=[float(x) for x in fair], redrawn=[float(tops.mean()), float(tops.std())], worth=float(worth * n), curve=(total - total.max()).tolist())

    # 4. hidden years: which shape forecasts best?
    order = np.random.default_rng(CONFIG["seed"]).permutation(len(YEARS)) % CONFIG["folds"]
    found = {str(L): [np.full(y.shape, np.nan), np.full(y.shape, np.nan)] for L in CONFIG["lengths"]}
    for fold in range(CONFIG["folds"]):
        hidden = order == fold
        seen, late = np.where(hidden, np.nan, y), np.where(hidden, y, np.nan)
        part = table(seen)
        said = np.asarray(by_year(jnp.asarray(part.peak), jnp.asarray(seen)))[..., ~hidden]
        for L in CONFIG["lengths"]:
            w, _ = believed(part, said, listening(away, L))
            got = score(jnp.asarray(draw(part, w, CONFIG["seed"])), jnp.asarray(late))
            for keep, new in zip(found[str(L)], got, strict=True):
                keep[:, hidden] = np.asarray(new)[:, hidden]
        print("fold", fold, {L: round(float(np.nanmean(v[0])), 4) for L, v in found.items()}, flush=True)
    base, chosen = found["0"][0].mean(0), found[str(CONFIG["chosen"])][0].mean(0)
    error = lambda gain: float(100 * gain.std(ddof=1) / np.sqrt(len(gain)))
    out["scores"] = {}
    for L, (nats, chance) in found.items():
        gain = nats.mean(0) - base  # of a year, the mean over the cells
        out["scores"][L] = dict(
            nats=float(nats.mean()), gain=float(100 * gain.mean()), error=error(gain),
            # and against the choice of the page, year by year
            behind=[float(100 * (chosen - nats.mean(0)).mean()), error(chosen - nats.mean(0))],
            better=float((nats.mean(1) > found["0"][0].mean(1)).mean()),
            passed={str(r): float(100 * (chance < r).mean()) for r in CONFIG["rare"]},
        )

    # 5. the 100-year level with each choice
    maps = {}
    for L in CONFIG["lengths"]:
        w, gain = believed(fits, years, listening(away, L))
        at = told(level(draw(fits, w, CONFIG["seed"]), CONFIG["period"]))
        maps[f"shape_{L}"], maps[f"error_{L}"] = middle_of(w)
        maps[f"level_{L}"] = at
        out["scores"][str(L)] |= dict(wide=float(np.median(at[:, 2] / at[:, 1])), worth=float(np.median(gain * listening(away, L).sum(1))))
    np.savez_compressed(HERE / "fits/every.npz", y=y, best=best, state=state[0], unbraked=ends[0], **maps)
    (HERE / "fits/every.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "shapes"}, indent=1))
