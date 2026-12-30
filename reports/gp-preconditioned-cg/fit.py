"""Fit the nine settings on parts of the record that are small enough for a dense solve.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:fit

The score is the sum over eight lists of readings: four draws of whole cruises from all 20 years, one in eleven,
which see the rhythm, and four whole years, which see the weather between ships. No hidden cruise is in a list.
"both" is what the page uses. "cruises" and "years" use one kind of list only, to see how much the lists matter.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import (
    FIRST_GUESS,
    HERE,
    SEED,
    TINY,
    YEAR,
    Settings,
    around,
    hidden_cruises,
    ships,
    trend,
)
from scipy.linalg import cho_solve, cholesky
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, PART, YEARS = CONFIG["draws"], CONFIG["part"], CONFIG["years"]
LIMITS = np.log(CONFIG["limits"])


def score(where, y, logs):
    """The log-likelihood and its slopes for the logarithms of the settings, dense."""
    s = Settings(*np.exp(logs))
    xyz, day, N = where[:, :3], where[:, 3], len(y)
    square = (xyz**2).sum(1)
    far = np.sqrt(3 * np.maximum(square[:, None] + square - 2 * xyz @ xyz.T, 0))
    late = np.sqrt(3) * np.abs(day[:, None] - day)
    a = far / s.far_s
    fade = np.exp(np.cos(2 * np.pi * (day[:, None] - day) / YEAR) - 1 - a) * s.size_s**2
    K = (1 + a) * fade
    parts = [2 * K, a**2 * fade]  # the slope of K for the logarithm of each setting
    for size, reach, memory in s.passing:
        b, c = far / reach, late / memory
        fade = np.exp(np.maximum(-b - c, TINY)) * size**2
        part = (1 + b) * (1 + c) * fade
        K += part
        parts += [2 * part, b**2 * (1 + c) * fade, c**2 * (1 + b) * fade]
    K[np.diag_indices(N)] += s.noise**2
    root = cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    v = cho_solve((root, True), y)
    value = -0.5 * y @ v - np.log(np.diag(root)).sum() - 0.5 * N * np.log(2 * np.pi)
    inverse = np.tril(dpotri(root, lower=True)[0])
    inverse += np.tril(inverse, -1).T
    G = 0.5 * (np.outer(v, v) - inverse)
    return value, np.array(
        [*(np.vdot(G, part) for part in parts), 2 * s.noise**2 * np.trace(G)]
    )


def lists(sea):
    """The readings and places of the eight lists."""
    seen = sea.pick(~hidden_cruises(sea))
    line = trend(seen)
    ids = np.random.default_rng(SEED).permutation(np.unique(seen.cruise))
    rows = [np.isin(seen.cruise, ids[k::PART]) for k in range(DRAWS)] + [
        seen.year == year for year in YEARS
    ]
    return [(seen.pick(r).where, around(seen.pick(r), line)) for r in rows]


def fit(data, pool, start=FIRST_GUESS):
    tried = []

    def loss(logs):
        values, slopes = zip(*pool.map(score, *zip(*data), [logs] * len(data)))
        tried.append(-sum(values))
        print(len(tried), round(tried[-1], 1), np.exp(logs).round(2), flush=True)
        return tried[-1] / 1000, -np.sum(slopes, 0) / 1000

    found = minimize(
        loss,
        np.log(start),
        jac=True,
        method="L-BFGS-B",
        bounds=LIMITS,
        options=dict(gtol=2e-3, ftol=1e-7),
    )
    return dict(
        settings=Settings(*np.exp(found.x).round(4))._asdict(),
        score=round(-1000 * found.fun, 2),
        start=round(-tried[0], 2),
        evaluations=len(tried),
        message=str(found.message),
    )


if __name__ == "__main__":
    data = lists(ships())
    print([len(y) for _, y in data])
    with ProcessPoolExecutor(3) as pool:
        out = dict(both=fit(data, pool))
        best = Settings(**out["both"]["settings"])
        out |= dict(
            cruises=fit(data[:DRAWS], pool, best), years=fit(data[DRAWS:], pool, best)
        )
    (HERE / "fits/settings.json").write_text(
        json.dumps(dict(lists=[len(y) for _, y in data], **out), indent=1) + "\n"
    )
