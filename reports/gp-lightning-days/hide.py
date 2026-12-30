"""Whole pieces are hidden, the settings are fitted without them, and the forecasts are scored next to simple rivals.

pixi run dvc repro reports/gp-lightning-days/dvc.yaml:hide
"""

import json
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pyrox_lgm as lgm
import scipy.optimize as so
from maps import START
from model import (
    HERE,
    LAPLACE,
    SEED,
    at_the_pads,
    averaged,
    counts,
    ep,
    fit,
    of_the_month,
    on_the_map,
    record,
    season,
)
from scipy.stats import betabinom, binom

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


z = record()
FOLDS, YEAR = CONFIG["folds"], CONFIG["year"]


# ---- the map: squares of 6 x 6 cells
def squares():
    rows, columns = len(z["lat"]), len(z["lon"])
    return np.repeat(
        np.repeat(np.arange(rows // 6 * (columns // 6)).reshape(rows // 6, -1), 6, 0),
        6,
        1,
    ).ravel()


def under_a_gaussian(n, mean, sd, order=40):
    """P(k) for every count k, when f is Gaussian and k is binomial."""
    x, w = np.polynomial.hermite_e.hermegauss(order)
    p = 1 / (1 + np.exp(-(mean[:, None] + sd[:, None] * x)))
    every = np.arange(int(n) + 1)
    return (
        binom.pmf(every[None, None, :], int(n), p[:, :, None])
        * (w / w.sum())[None, :, None]
    ).sum(1)


def forecast(result, new, n):
    """P(k) in new cells: under the Gaussian of each setting, then weighed, since the mix isn't a Gaussian."""
    table = 0.0
    for i, weight in enumerate(np.asarray(result.theta_weights)):
        one = replace(
            result,
            theta_weights=jnp.ones(1),
            theta_points=result.theta_points[i : i + 1],
            latent_means=result.latent_means[i : i + 1],
            newton_iters=result.newton_iters[i : i + 1],
        )
        mean, var = one.predict_moments(new)
        table = table + weight * under_a_gaussian(
            n, np.asarray(mean), np.sqrt(np.asarray(var))
        )
    return table


def beta(share, strength, n):
    every = np.arange(int(n) + 1)[None]
    share = np.clip(share, 1e-3, 1 - 1e-3)[:, None]
    return betabinom.pmf(every, int(n), share * strength, (1 - share) * strength)


def strength(share, k, n):
    """How sure a rival may be, from the seen cells."""
    cost = lambda s: (
        -np.log(beta(share, np.exp(s), n)[np.arange(len(k)), k.astype(int)]).mean()
    )
    return float(np.exp(so.minimize_scalar(cost, bounds=(-2, 9), method="bounded").x))


def nearest(from_km, share, to_km, five=5):
    d = ((to_km[:, None] - from_km[None]) ** 2).sum(-1)
    return share[np.argsort(d, 1)[:, :five]].mean(1)


def judge(table, k):
    """Score in nats a cell, and whether the count is inside the middle 95 %."""
    up = table.cumsum(1)
    i = np.arange(len(k)), k.astype(int)
    below = up[i] - table[i]
    return (
        np.log(table[i]),
        (up[i] > 0.025) & (below < 0.975),
        (table * np.arange(table.shape[1])).sum(1),
    )


def the_map():
    square, km, rows = squares(), z["km"], []
    order = np.random.default_rng(SEED).permutation(square.max() + 1)
    others = [y for y in range(2010, 2026) if y != YEAR]
    for month in range(1, 13):
        k, n = of_the_month(z, YEAR, month)
        past = [of_the_month(z, y, month) for y in others]
        usual = sum(a for a, _ in past) / sum(b for _, b in past)
        for fold in range(FOLDS):
            hidden = np.isin(square, order[fold::FOLDS])
            seen = ~hidden
            model = on_the_map(km)
            table = counts(km[seen], k[seen], n, km.min(0))
            new = dict(
                field=counts(km[hidden], k[hidden] + 1, n, km.min(0))["field"],
                offset=np.full(hidden.sum(), table["offset"][0]),
            )
            said = {}
            for name, how in dict(grid="auto", one="eb").items():
                r = lgm.inla(
                    model,
                    table,
                    strategy="vb",
                    integration=how,
                    theta_init=START,
                    theta_tol=1e-3,
                )
                said[name] = forecast(r, new, n)
            near = nearest(km[seen], k[seen] / n, km[hidden])
            inner = np.empty(seen.sum())
            for s in np.unique(
                square[seen]
            ):  # the same distance to go as in the hidden squares
                m = square[seen] == s
                inner[m] = nearest(km[seen][~m], k[seen][~m] / n, km[seen][m])
            flat = np.full(seen.sum(), k[seen].mean() / n)
            said["near"] = beta(near, strength(inner, k[seen], n), n)
            said["years"] = beta(usual[hidden], strength(usual[seen], k[seen], n), n)
            said["share"] = beta(flat[: hidden.sum()], strength(flat, k[seen], n), n)
            row = dict(month=month, fold=fold, cells=int(hidden.sum()), days=n)
            for name, t in said.items():
                score, inside, middle = judge(t, k[hidden])
                row[name] = dict(
                    score=float(score.mean()),
                    inside=float(inside.mean()),
                    rms=float(np.sqrt(((middle - k[hidden]) ** 2).mean())),
                )
            rows.append(row)
        print(
            month,
            {
                w: round(
                    np.mean([r[w]["score"] for r in rows if r["month"] == month]), 3
                )
                for w in said
            },
            flush=True,
        )
    return rows


# ---- the record: blocks of ten days
def logistic(X, y, ridge=1e-3):
    """Plain logistic regression by Newton."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(
            (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(b)),
            X.T @ (y - p) - ridge * b,
        )
        b += step
        if abs(step).max() < 1e-10:
            break
    return b


def the_record(block=10):
    y, known = at_the_pads(z)
    N = len(y)
    times, X = (
        jnp.arange(N, dtype=float),
        np.asarray(season(jnp.arange(N, dtype=float))),
    )
    order = np.random.default_rng(SEED).permutation(N // block + 1)
    piece, place = np.arange(N) // block, np.arange(N) % block
    chance = {
        w: np.full(N, np.nan) for w in ("ep", "laplace", "season", "years", "near")
    }
    fitted = []
    go = {
        k: jax.jit(
            lambda q, seen, how=how: (
                lambda r: (r.log_marginal_approx, r.converged, r.q_mean, r.q_var)
            )(fit(q, times, jnp.asarray(y), seen, how))
        )
        for k, how in dict(ep=ep(), laplace=LAPLACE).items()
    }
    begin = dict(ep=[1.42, 0.12], laplace=[0.38, 0.84])
    about = np.minimum(np.arange(N) % 365.25, 365)
    for fold in range(FOLDS):
        hidden = np.isin(piece, order[fold::FOLDS])
        seen = known & ~hidden
        for name, run in go.items():

            def cost(q, run=run, seen=jnp.asarray(seen)):
                value, settled, *_ = run(jnp.asarray(q), seen)
                return -float(value) if settled else 1e6

            q = so.minimize(
                cost,
                begin[name],
                method="Nelder-Mead",
                options=dict(xatol=0.02, fatol=0.05, maxiter=60),
            ).x
            _, settled, mean, var = run(jnp.asarray(q), jnp.asarray(seen))
            assert bool(settled)
            chance[name][hidden] = np.asarray(averaged(mean, var))[hidden]
            fitted.append(
                dict(
                    fold=fold,
                    way=name,
                    size=float(np.exp(q[0])),
                    memory=float(np.exp(q[1])),
                )
            )
            print(fitted[-1], flush=True)
        chance["season"][hidden] = 1 / (
            1 + np.exp(-X[hidden] @ logistic(X[seen], y[seen]))
        )
        for i in np.flatnonzero(hidden):
            apart = abs(about[seen] - about[i])
            m = np.minimum(apart, 365.25 - apart) <= 7
            chance["years"][i] = (y[seen][m].sum() + 0.5) / (m.sum() + 1)
        for p in range(
            block
        ):  # season, the last day seen before and the first one after, one regression for each place in a block
            a, b = np.arange(N) - p - 1, np.arange(N) + block - p
            both = (a >= 0) & (b < N)
            a, b = np.clip(a, 0, N - 1), np.clip(b, 0, N - 1)
            F = np.concatenate([X, y[a][:, None], y[b][:, None]], 1)
            train = seen & both & seen[a] & seen[b]
            test = hidden & (place == p)
            here = test & both & seen[a] & seen[b]
            chance["near"][test] = chance["season"][test]
            chance["near"][here] = 1 / (
                1 + np.exp(-F[here] @ logistic(F[train], y[train]))
            )
    gap = np.minimum(place + 1, block - place)
    log = lambda p, m: float(np.log(np.where(y[m] == 1, p[m], 1 - p[m])).mean())
    out = dict(
        fitted=fitted,
        days=int(known.sum()),
        all={
            w: dict(score=log(p, known), brier=float(((p - y)[known] ** 2).mean()))
            for w, p in chance.items()
        },
    )
    out["gap"] = [
        dict(days=int(d), n=int(m.sum()), **{w: log(p, m) for w, p in chance.items()})
        for d in range(1, block // 2 + 1)
        for m in [known & (gap == d)]
    ]
    # the difference to the best rival, block by block
    each = lambda p: np.log(np.where(y == 1, p, 1 - p))
    for w in ("laplace", "season", "near"):
        d = np.array(
            [
                (each(chance["ep"]) - each(chance[w]))[known & (piece == b)].sum()
                for b in np.unique(piece[known])
            ]
        )
        out["all"][w]["ep_ahead"], out["all"][w]["ep_ahead_error"] = (
            float(d.sum()),
            float(d.std() * np.sqrt(len(d))),
        )
    edges = np.linspace(0, 1, 11)
    out["calibration"] = {
        w: [
            dict(said=float(p[m].mean()), true=float(y[m].mean()), n=int(m.sum()))
            for a, b in zip(edges[:-1], edges[1:], strict=True)
            for m in [known & (p >= a) & (p < b)]
            if m.sum() > 50
        ]
        for w, p in chance.items()
    }
    return out


if __name__ == "__main__":
    part = sys.argv[1]
    out = {"record": the_record, "map": the_map}[part]()
    (HERE / f"fits/hide_{part}.json").write_text(json.dumps(out, indent=1) + "\n")
