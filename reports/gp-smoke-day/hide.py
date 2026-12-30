"""Hidden squares of 150 km, at twenty moments, and sensors that stop at 5 miles instead of 10.

pixi run dvc repro reports/gp-smoke-day/dvc.yaml:hide
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from model import (
    BOX,
    HERE,
    SEED,
    START,
    Data,
    blurred,
    cavity,
    climb,
    full,
    kernel,
    moments,
    prior,
    reports,
    top,
    yes_no,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDS = CONFIG["folds"]
SQUARE = CONFIG["square"]  # km
NEAREST = CONFIG["nearest"]
FEW = CONFIG["few"]  # stations below 3 miles
STOP = CONFIG["stop"]  # miles


def folds(where):
    """A number from 0 to 4 for each station, the same for all stations of one square and for all moments."""
    k = np.floor(np.asarray(where) / SQUARE).astype(int) + 20
    return np.random.default_rng(SEED).integers(FOLDS, size=(40, 40))[k[:, 0], k[:, 1]]


def fitted(data, way, start=START, free=(0, 1, 2, 3)):
    """The settings with the highest evidence, and the Gaussian of the field at the readings."""
    p, _ = climb(data, way, start=start, free=free)
    data = jax.tree.map(jnp.asarray, data)
    L = jnp.linalg.cholesky(prior(p, data.where))
    if way == "ep":
        nat, lam, m, S, *_ = moments(L, p, data)
    else:
        m, S, _, _, lam = top(L, p, data)
        nat = (
            -jnp.asarray(blurred(data.low, data.high, m, 0.0, jnp.exp(p[3]))[2]) * m
            + blurred(data.low, data.high, m, 0.0, jnp.exp(p[3]))[1]
        )
    return p, L, m, S, nat, lam


def ahead(p, L, m, S, where, new):
    """The mean and the variance of the field at the hidden stations."""
    cross = kernel(p, jnp.asarray(where), jnp.asarray(new))
    A = jax.scipy.linalg.cho_solve((L, True), cross)
    return p[0] + A.T @ (m - p[0]), jnp.exp(2 * p[1]) - (cross * A).sum(0) + (
        A * (S @ A)
    ).sum(0)


@jax.jit
@jax.value_and_grad
def plain(p, where, y):
    """−log p(y) with Gaussian noise."""
    L = jnp.linalg.cholesky(prior(p, where) + jnp.exp(2 * p[3]) * jnp.eye(len(y)))
    z = jax.scipy.linalg.solve_triangular(L, y - p[0], lower=True)
    return (0.5 * z @ z + jnp.log(jnp.diag(L)).sum()) / len(y)


def as_numbers(where, y):
    """A GP with Gaussian noise that takes "10 miles" for 10 miles."""
    where, y = jnp.asarray(where), jnp.asarray(y)
    p = jnp.asarray(
        so.minimize(
            lambda q: tuple(np.asarray(v) for v in plain(jnp.asarray(q), where, y)),
            START,
            jac=True,
            method="L-BFGS-B",
            bounds=BOX,
        ).x
    )
    K = prior(p, where)
    S = jnp.linalg.solve(jnp.eye(len(y)) + K / jnp.exp(2 * p[3]), K)
    return p, jnp.linalg.cholesky(K), p[0] + S @ (y - p[0]) / jnp.exp(2 * p[3]), S


def said(p, m, v, low, high):
    return np.asarray(
        blurred(jnp.asarray(low), jnp.asarray(high), m, v, jnp.exp(p[3]))[0]
    )


def one(hour, fold):
    r = reports(hour)
    data, miles = full(r), r.miles
    away = folds(data.where) == fold
    seen, hidden = Data(*(c[~away] for c in data)), Data(*(c[away] for c in data))
    clear = miles[away] >= 3
    line = np.full(away.sum(), np.log(3.0))
    logs, chances = {}, {}  # of the report that came, and of less than 3 miles

    def judge(name, p, m, v):
        logs[name] = said(p, m, v, hidden.low, hidden.high)
        chances[name] = np.exp(said(p, m, v, -np.inf * np.ones(len(line)), line))

    p, *ep = fitted(seen, "ep")
    judge("ep", p, *ahead(p, *ep[:3], seen.where, hidden.where))
    q, *lap = fitted(seen, "laplace", np.asarray(p))
    judge("laplace", q, *ahead(q, *lap[:3], seen.where, hidden.where))
    s, *number = as_numbers(seen.where, np.log(np.maximum(miles[~away], 0.1)))
    judge("as_numbers", s, *ahead(s, *number, seen.where, hidden.where))
    two = np.isfinite(seen.high)
    if two.sum() > 20:
        some = Data(*(c[two] for c in seen))
        s, *rest = fitted(some, "ep", np.asarray(p))
        judge("dropped", s, *ahead(s, *rest[:3], some.where, hidden.where))
    # without a GP: shares among the nearest stations, and among all. "The same report" means the same limits
    same = (seen.low[None] == hidden.low[:, None]) & (
        seen.high[None] == hidden.high[:, None]
    )
    under = np.broadcast_to(miles[~away] < 3, same.shape)
    kinds = len({(a, b) for a, b in zip(data.low, data.high, strict=True)})
    all_, all_under = (
        (same.sum(1) + 1) / (same.shape[1] + kinds),
        (under.sum(1) + 1) / (same.shape[1] + 2),
    )
    near = np.argsort(((hidden.where[:, None] - seen.where[None]) ** 2).sum(2), 1)[
        :, :NEAREST
    ]
    pick = lambda x: np.take_along_axis(x, near, 1).sum(1)
    logs["nearest"], chances["nearest"] = (
        np.log((pick(same) + all_) / (NEAREST + 1)),
        (pick(under) + all_under) / (NEAREST + 1),
    )
    logs["shares"], chances["shares"] = np.log(all_), all_under
    out = dict(
        hour=hour,
        fold=fold,
        n=int(away.sum()),
        clear=clear.astype(int).tolist(),
        open=np.isinf(hidden.high).astype(int).tolist(),
        logs={k: v.tolist() for k, v in logs.items()},
        chances={k: v.tolist() for k, v in chances.items()},
    )
    if (miles < 3).sum() >= FEW:
        bits = yes_no(r)
        seen, out["yes_no"] = Data(*(c[~away] for c in bits)), {}
        for way in ("ep", "laplace"):
            s, *fit = fitted(seen, way, np.asarray(p), (0, 1, 2))
            m, v = ahead(s, *fit[:3], seen.where, hidden.where)
            out["yes_no"][way] = np.exp(
                said(s, m, v, -np.inf * np.ones(len(line)), line)
            ).tolist()
    return out


def stopped(hour):
    """All sensors stop at 5 miles. What do we say about the numbers above it, at the same stations?"""
    r = reports(hour)
    data, above = full(r), r.low >= 4
    cut = Data(
        data.where,
        np.where(above, np.log(4.5), data.low),
        np.where(above, np.inf, data.high),
    )
    out = dict(hour=hour, n=int(above.sum()), logs={})
    for way in ("ep", "laplace"):
        p, _, m, S, nat, lam = fitted(cut, way)
        mc, vc = cavity(m, jnp.diag(S), nat, lam)
        inside, whole = (
            said(p, mc, vc, data.low, data.high),
            said(p, mc, vc, cut.low, cut.high),
        )
        out["logs"][way] = (inside - whole)[above].tolist()
    _, index, count = np.unique(
        np.column_stack([data.low, data.high])[above],
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    # the shares of these numbers at this very moment, which nobody would know
    out["logs"]["true_shares"] = np.log(count[index] / above.sum()).tolist()
    return out


def job(kind, *task):
    return dict(kind=kind, **(one if kind == "squares" else stopped)(*task))


if __name__ == "__main__":
    hours = [float(h) for h in range(6, 121, 6)]
    rows = run_jobs(
        job,
        [("squares", h, k) for h in hours for k in range(FOLDS)]
        + [("stopped", h) for h in hours],
        tasks_per_process=8,
    )
    (HERE / "fits/hidden.json").write_text(json.dumps(rows))
    squares, cut = ([r for r in rows if r["kind"] == k] for k in ("squares", "stopped"))
    for name in squares[0]["logs"]:
        kept = [r for r in squares if name in r["logs"]]
        logs, chance, clear = (
            np.concatenate([r[a][name] if a != "clear" else r[a] for r in kept])
            for a in ("logs", "chances", "clear")
        )
        print(
            name,
            len(logs),
            "nats",
            round(logs.mean(), 4),
            "Brier",
            round(((chance - (1 - clear)) ** 2).mean(), 4),
        )
    for way in ("ep", "laplace"):
        chance, clear = (
            np.concatenate([x(r) for r in squares if "yes_no" in r])
            for x in (lambda r: r["yes_no"][way], lambda r: r["clear"])
        )
        print(
            "yes_no",
            way,
            len(clear),
            "Brier",
            ((chance - (1 - clear)) ** 2).mean(),
            "nats",
            np.log(np.where(clear == 1, 1 - chance, chance)).mean(),
        )
    for name in cut[0]["logs"]:
        print("stopped", name, np.concatenate([r["logs"][name] for r in cut]).mean())
