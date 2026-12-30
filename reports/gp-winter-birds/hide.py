"""Hide whole days of every survey, fit again without them, and predict their birds.

    pixi run dvc repro reports/gp-winter-birds/dvc.yaml:hide

The days of a cruise are dealt to five folds. A method says how likely every count is on a transect of a hidden day, and
is scored with the logarithm of the chance that it gave to the count that came.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from model import (
    BIRDS,
    HERE,
    NODES,
    SEED,
    WEIGHTS,
    Data,
    birds,
    climb,
    prior,
    smooth,
    spread,
)
from scipy.special import gammaln, logsumexp
from surveys import all_surveys

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDS, NEAR = CONFIG["folds"], CONFIG["near"]
NOTHING = CONFIG["nothing"]  # km²


def counts(y, rate, alpha):
    """log p(y) of a negative binomial, and the chance of any bird."""
    log = (
        gammaln(y + alpha)
        - gammaln(alpha)
        - gammaln(y + 1)
        + alpha * np.log(alpha / (alpha + rate))
        + y * np.log(rate / (alpha + rate))
    )
    return log, 1 - (1 + rate / alpha) ** -alpha


def mixed(y, known, mean, sd, alpha):
    """The same when the logarithm of the density is only known as a Gaussian."""
    log, any_bird = counts(
        y[:, None],
        known[:, None] * np.exp(np.clip(mean[:, None] + sd[:, None] * NODES, -30, 12)),
        alpha,
    )
    return logsumexp(log + np.log(WEIGHTS), axis=1), any_bird @ WEIGHTS


def rivals(old, new):
    """One density for the whole cruise, and the density of the nearest transects. Both with a fitted α."""
    y, known = old.y, old.known
    base = y.sum() / known.sum()
    far = np.sqrt(
        (((new.where[:, None] - old.where[None]) / np.array([1, 1, 10.0])) ** 2).sum(2)
    )
    inner = np.sqrt(
        (((old.where[:, None] - old.where[None]) / np.array([1, 1, 10.0])) ** 2).sum(2)
    )
    other_day = old.where[:, None, 2] != old.where[None, :, 2]
    inner = np.where(
        other_day, inner, np.inf
    )  # in the practice round the neighbours come from other days too

    def near(d):
        first = np.argsort(d, 1)[:, :NEAR]
        return (y[first].sum(1) + base) / (known[first].sum(1) + 1.0)

    out = {}
    for name, here, there in (
        ("base", np.full(len(y), base), np.full(len(new.y), base)),
        ("near", near(inner), near(far)),
    ):
        best = so.minimize_scalar(
            lambda a: -counts(y, known * here, np.exp(a))[0].sum(),
            bounds=(-5, 6),
            method="bounded",
        ).x
        out[name] = counts(new.y, new.known * there, np.exp(best))
    return out


def one(cruise, kind, start):
    data = birds(cruise, kind)
    days = data.where[:, 2].astype(int)
    fold = (
        np.random.default_rng(SEED).permutation(np.arange(days.max() + 1))[days] % FOLDS
    )
    logs, chances = {}, {}
    for k in range(FOLDS):
        out = fold == k
        if not out.any() or not (data.y[~out] > 0).any():
            continue
        # a hidden transect stays in the table as one that watched nothing: the same fit, and nothing is compiled again
        blind = jax.tree.map(
            jnp.asarray,
            Data(
                data.where,
                np.where(out, 0.0, data.y),
                np.where(out, NOTHING, data.known),
            ),
        )
        old, new = Data(*(v[~out] for v in data)), Data(*(v[out] for v in data))
        p, _, f = climb(BIRDS, blind, np.array(start), steps=15)
        K, alpha = prior(p, blind.where), float(np.exp(p[4]))
        _, _, mp, Sp, _ = smooth(BIRDS, K, p[0], blind, p[4])
        said = rivals(old, new)
        for name, mid, S in (
            ("laplace", f, spread(BIRDS, K, f, blind, p[4])),
            ("averaged", mp, Sp),
            ("mode", f, 0 * K),
        ):
            said[name] = mixed(
                new.y,
                new.known,
                np.asarray(mid)[out],
                np.sqrt(np.maximum(np.asarray(jnp.diag(S))[out], 0)),
                alpha,
            )
        for name, (log, any_bird) in said.items():
            logs.setdefault(name, []).extend(log.tolist())
            chances.setdefault(name, []).extend(
                ((any_bird - (new.y > 0)) ** 2).tolist()
            )
    return dict(
        cruise=cruise,
        kind=kind,
        n=len(logs["base"]),
        logs={k: float(np.mean(v)) for k, v in logs.items()},
        brier={k: float(np.mean(v)) for k, v in chances.items()},
    )


if __name__ == "__main__":
    start = {
        (r["cruise"], r["kind"]): r["p"]
        for r in json.loads((HERE / "fits/surveys.json").read_text())
    }
    rows = run_jobs(
        one, [(*key, start[key]) for key in all_surveys()], tasks_per_process=8
    )
    n = np.array([r["n"] for r in rows])
    said = {}
    for name in rows[0]["logs"]:
        score, brier = (
            np.array([r[what][name] for r in rows]) for what in ("logs", "brier")
        )
        gain = score - np.array([r["logs"]["laplace"] for r in rows])
        lost, far = (
            ~np.isfinite(score),
            gain < -1,
        )  # no number at all, and more than one nat per transect worse
        line = dict(
            lost=int(lost.sum()),
            far=int(far.sum()),
            better=int((gain > 0).sum()),
            median=float(np.nanmedian(gain)),
        )
        for what, keep in (
            ("", ~lost),
            ("_fine", ~lost & ~far),
        ):  # on all surveys with a number, and without the far ones
            w = n[keep] / n[keep].sum()
            mean = float(w @ gain[keep])
            line |= {
                f"nats{what}": float(w @ score[keep]),
                f"brier{what}": float(w @ brier[keep]),
                f"gain{what}": mean,
                f"error{what}": float(np.sqrt(((w * (gain[keep] - mean)) ** 2).sum())),
            }
        said[name] = line
        print(name, {k: round(v, 4) for k, v in line.items()})
    (HERE / "fits/hidden.json").write_text(
        json.dumps(
            dict(surveys=len(rows), transects=int(n.sum()), methods=said, rows=rows),
            indent=1,
        )
    )
