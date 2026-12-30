"""The numbers of tutorial 13.2: which of the three numbers of a GEV earn a map of their own."""

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
from fields import CONFIG as SHARED, HERE, again, ball, between, dials, draw, learn, sheet
from fit_location import told
from network import alone, apart, coastal
from rain import gauges, judged, stations, summed_up, votes_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ALL = np.ones(3)
# which numbers have a field, and which ones have an own bit at each place
FIELDS = {"location": [1, 0, 0], "scale": [1, 1, 0], "shape": [1, 1, 1]}


def pinned(fit, C, X, years, count):
    """The share of the variance of each field that the stations at X take away, in the middle of the map, if each has a record of `years`: (years, number). The dials and the means are taken as known."""
    s = fit.sheet
    size, length, own = (
        jnp.asarray([row[0] for row in fit.told()[k]]) for k in ("size", "length", "own")
    )
    s = s._replace(reach=jnp.zeros_like(s.reach))
    one = lambda P: jnp.ones((len(P), 1))
    K = between(s, size, length, X, X, one(X), one(X))
    K = K + (own**2)[:, None, None] * jnp.eye(len(X))
    k = between(s, size, length, C, X, one(C), one(X))
    # the typical vote of one year, at every station
    A = np.asarray(fit.votes.A)
    W = np.median(np.einsum("jab,jcb->jac", A, A) / count[:, None, None], 0)
    n, out = len(X), []
    for T in years:
        # K stands for the three numbers apart, W ties them together at a station
        noise = jnp.linalg.inv(jnp.asarray(W * T))
        S = jnp.zeros((n, 3, n, 3))
        S = S.at[:, jnp.arange(3), :, jnp.arange(3)].set(K)
        S = S.at[jnp.arange(n), :, jnp.arange(n), :].add(noise)
        inverse = jnp.linalg.inv(S.reshape(3 * n, 3 * n)).reshape(n, 3, n, 3)
        less = jnp.einsum("acx,xaza,acz->ac", k, inverse, k)
        out.append(jnp.median(less / size[:, None] ** 2, 1).tolist())
    return out


def draw_at_stations(fit):
    """Draws of the numbers of the stations themselves: the field and the own part, given all votes."""
    # a second place at the station, with a kernel that also holds the own part: a prior draw at the stations, moved by the votes
    s, votes = fit.sheet, fit.votes
    A = np.asarray(votes.A)
    n, rng, out = len(A), np.random.default_rng(CONFIG["seed"]), []
    c = np.cumsum(fit.weight)
    one = jnp.ones((n, 1))
    for u in (np.arange(CONFIG["dials"]) + 0.5) / CONFIG["dials"]:
        t = jnp.asarray(fit.t[min(np.searchsorted(c / c[-1], u), len(c) - 1)])
        size, length, own = dials(t, s)
        K = between(s, size, length, fit.X, fit.X, one, one)
        K = np.asarray(K + (own**2 + 1e-9)[:, None, None] * jnp.eye(n))
        S = np.zeros((n, 3, n, 3))
        S[:, range(3), :, range(3)] = K
        S = S.reshape(3 * n, 3 * n)
        W = np.zeros((n, 3, n, 3))
        W[range(n), :, range(n)] = np.einsum("jab,jcb->jac", A, A)
        h = np.asarray(votes.h).ravel()
        # (S⁻¹ + W)⁻¹ = S − S (W⁻¹ + S)⁻¹ S, written so that a flat vote does no harm
        cov = np.linalg.solve(np.eye(3 * n) + S @ W.reshape(3 * n, 3 * n), S)
        centre = np.tile(np.asarray(s.centre), n)
        mean = centre + cov @ (h - W.reshape(3 * n, 3 * n) @ centre)
        L = np.linalg.cholesky((cov + cov.T) / 2 + 1e-12 * np.eye(3 * n))
        out.append(mean + rng.normal(size=(CONFIG["each"], 3 * n)) @ L.T)
    return np.concatenate(out).reshape(-1, n, 3)


def ovals(draws):
    """The middle of each number of each station, and the oval of log(σ/μ) and ξ: their means, spreads and correlation."""
    pair = draws[..., 1:]
    m, s = pair.mean(0), pair.std(0)
    r = ((pair - m) / s).prod(-1).mean(0)
    return dict(
        middle=np.median(draws, 0).tolist(),
        oval=np.column_stack([m, s, r]).tolist(),
    )


if __name__ == "__main__":
    where, _, y = stations()
    X, votes = ball(where.lat, where.lon), votes_of(y, seed=CONFIG["seed"])
    new, tops = gauges()
    Z, sea = ball(new.lat, new.lon), coastal(new)
    near = apart(np.r_[new.lat, where.lat], np.r_[new.lon, where.lon])
    near = near[: len(new), len(new) :].min(1)
    parts = dict(all=near >= 0, sea=sea, rest=~sea, close=near < CONFIG["close"])
    F, G = (np.stack([np.ones(len(w)), coastal(w)], 1) for w in (where, new))
    two = np.array(CONFIG["two"])[:, None]
    fits = dict(
        group=(learn(votes, X, sheet("rain", 0 * ALL, alone=ALL), seed=CONFIG["seed"]), None),
        two=(learn(votes, X, sheet("rain", 0 * ALL, two, ALL), F, seed=CONFIG["seed"]), G),
    )
    for name, on in FIELDS.items():
        fits[name] = learn(votes, X, sheet("rain", on), seed=CONFIG["seed"]), None
    out = {}
    for name, (fit, features) in fits.items():
        nats, chance = judged(draw(fit, Z, features, seed=CONFIG["seed"]), tops)
        out[name] = dict(
            evidence=fit.evidence,
            worth=fit.worth(),
            told=fit.told(),
            tests={k: summed_up(nats, chance, p) for k, p in parts.items()},
        )
        print(name, fit.evidence, fit.worth(), out[name]["tests"], flush=True)

    fit = fits["shape"][0]
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    C = ball(cells["lat"], cells["lon"])
    blocks = np.array_split(np.arange(len(C)), CONFIG["blocks"])
    smooth = [draw(fit, C[b], own=False, seed=CONFIG["seed"]) for b in blocks]
    maps = np.concatenate([told(d) for d in smooth])  # (cell, number, middle and ends)
    beside = coastal(pd.DataFrame({k: cells[k] for k in ("lat", "lon")}))
    # the mean of a region needs its cells in one draw
    some = slice(None, None, CONFIG["every"])
    d, beside = draw(fit, C[some], own=False, seed=CONFIG["seed"]), beside[some]
    d[..., :2] = np.exp(d[..., :2])
    # who sees more: the same stations for longer, or more stations
    ladder = CONFIG["years"]
    count = np.isfinite(y).sum(1)
    more = np.concatenate([X, Z])
    pins = dict(
        years=ladder,
        stations=pinned(fit, C, X, ladder, count),
        both=pinned(fit, C, more, ladder, count),
        places=[len(X), len(more)],
    )
    # each station three times: its record alone, the others about it, and both
    others = np.empty((SHARED["draws"], len(X), 3))
    folds = np.random.default_rng(CONFIG["seed"]).permutation(len(X)) % CONFIG["folds"]
    worst = np.inf  # what the draws of the dials are worth without a tenth of the stations, in the worst tenth
    for k in range(CONFIG["folds"]):
        left = folds == k
        fold = again(fit, votes.without(left), seed=CONFIG["seed"])
        worst = min(worst, fold.worth())
        others[:, left] = draw(fold, X[left], seed=CONFIG["seed"])
    three_ways = dict(record=alone(y, CONFIG["seed"]), others=others, both=draw_at_stations(fit))
    out = dict(
        fits=out,
        beside={
            k: told(d[:, p].mean(1)).tolist()
            for k, p in (("sea", beside), ("rest", ~beside))
        },
        cells=[int(beside.sum()), int((~beside).sum())],
        pins=pins,
        worth_left=worst,
        stations={k: ovals(d) for k, d in three_ways.items()},
        count=[int(sea.sum()), int((~sea).sum()), int((near < CONFIG["close"]).sum())],
    )
    (HERE / "fits/three.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/three.npz", maps=maps.astype("f4"))
    print(json.dumps({k: out[k] for k in ("beside", "cells", "pins", "count")}))
