"""Sixty days of winter with Gaussian noise, where a Kalman filter over every minute gives the exact answer.

    pixi run dvc repro reports/gp-island-hum/dvc.yaml:short

The minutes of an earthquake are left out. Writes
- `fits/exact.json`: the exact fit of three kernels;
- `fits/spacing.csv`: at those settings, the nats lost and the error of the map with inducing states, and with
  inducing values, for 1 to 96 states and 1 to 12 values a day;
- `fits/refit.csv`: the settings that the bound itself picks (Matérn-3/2), for a few numbers of states a day;
- `fits/averages.csv`: the rival, a Kalman filter over averages of 10 minutes to 6 hours;
- `fits/hidden.csv`: half a day hidden in every four, and guessed with the exact filter and with states.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.optimize
from model import HERE, MINUTES, WINTER, calm, one_core, plain, read_hum, states
from pyrox_ssm import MarkovGPPrior, MaternSDE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NAMES = "Matérn-1/2", "Matérn-3/2", "Matérn-5/2"
STARTS = tuple(tuple(np.log(pair)) for pair in CONFIG["starts"])
PER_DAY = CONFIG["per_day"]  # inducing times
MOST_VALUES = CONFIG[
    "most_values"
]  # inducing values: every reading depends on all of them
A_DAY = CONFIG["a_day"]
AVERAGES = CONFIG["averages"]  # minutes


def winter():
    times, y, seen = read_hum()
    n = WINTER * MINUTES
    return tuple(map(jnp.asarray, (times[:n], y[:n], calm(y, seen)[:n])))


def chain(theta, times, order):
    kernel = MaternSDE(jnp.exp(theta[0]), jnp.exp(theta[1]), order=order)
    return MarkovGPPrior(kernel, times, mean_fn=lambda t: jnp.full_like(t, theta[3]))


@eqx.filter_jit
def exact_score(theta, times, y, seen, order):
    return chain(theta, times, order).log_marginal(y, jnp.exp(2 * theta[2]), mask=seen)


@eqx.filter_jit
def exact_map(theta, times, y, seen, order):
    mean, cov, _ = chain(theta, times, order).smooth(
        y, jnp.exp(2 * theta[2]), mask=seen
    )
    return mean[:, 0] + theta[3], jnp.sqrt(cov[:, 0, 0])


@eqx.filter_jit
def with_states(theta, Z, times, y, seen, order):
    fit = plain(theta, Z, times, y, seen, order)
    mean, var = fit.predict(times)
    return fit.bound, mean, jnp.sqrt(var)


def matern(gap, theta, order):
    d = np.sqrt(2 * order + 1) * np.abs(gap) / np.exp(theta[1])
    return np.exp(theta[0] - d) * (1, 1 + d, 1 + d + d**2 / 3)[order]


def with_values(theta, Z, times, y, seen, order):
    """Titsias's bound with the values at `Z` as inducing variables, a day of readings at a time.

    In NumPy: XLA's triangular solves in a loop hang now and then on a CPU.
    """
    theta, Z, times, y, seen = (np.asarray(a) for a in (theta, Z, times, y, seen))
    size, noise, solve = (
        np.exp(theta[0]),
        np.exp(2 * theta[2]),
        scipy.linalg.solve_triangular,
    )
    L = np.linalg.cholesky(
        matern(Z[:, None] - Z, theta, order) + 1e-9 * size * np.eye(len(Z))
    )
    r = np.where(seen, y - theta[3], 0.0)
    outer, inner, lost, through = np.eye(len(Z)), 0.0, 0.0, []
    for day in np.arange(len(times)).reshape(-1, MINUTES):
        U = solve(
            L, matern(Z[:, None] - times[day], theta, order), lower=True
        )  # (M, 1440)
        through.append(U)
        U = U[:, seen[day]]
        outer += U @ U.T / noise
        inner += U @ r[day][seen[day]] / noise
        lost += U.shape[1] * size - (U**2).sum()
    R = np.linalg.cholesky(outer)
    a = solve(R, inner, lower=True)
    score = (
        -0.5 * (seen.sum() * np.log(2 * np.pi * noise) + r @ r / noise - a @ a)
        - np.log(np.diag(R)).sum()
        - lost / (2 * noise)
    )
    back = [solve(R, U, lower=True) for U in through]
    mean = np.concatenate([V.T @ a for V in back]) + theta[3]
    var = np.concatenate(
        [
            size - (U**2).sum(0) + (V**2).sum(0)
            for U, V in zip(through, back, strict=True)
        ]
    )
    return score, mean, np.sqrt(var)


def maximise(score, start, data):
    count = int(data[2].sum())
    slope = eqx.filter_jit(
        eqx.filter_value_and_grad(lambda theta, data: -score(theta, *data) / count)
    )

    def step(theta):
        value, g = slope(jnp.asarray(theta), data)
        return float(value), np.asarray(g)

    best = scipy.optimize.minimize(
        step,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3, 4), (-4, 5), (-2, 1), (-3, 3)],
        options=dict(maxiter=60, ftol=1e-11, gtol=1e-7),
    )
    return best.x, -best.fun * count


def named(theta):
    return dict(
        size=float(np.exp(theta[0] / 2)),
        memory_days=float(np.exp(theta[1])),
        noise=float(np.exp(theta[2])),
        mean=float(theta[3]),
    )


def exact_fit(order):
    data = winter()
    theta, score = maximise(
        lambda theta, *data: exact_score(theta, *data, order),
        [*STARTS[order], np.log(0.54), 0.3],
        data,
    )
    return dict(
        theta=theta.tolist(), score=score, readings=int(data[2].sum()), **named(theta)
    )


def spacing(order):
    data, theta = (
        winter(),
        jnp.asarray(
            json.loads((HERE / "fits/exact.json").read_text(encoding="utf-8"))[
                NAMES[order]
            ]["theta"]
        ),
    )
    best = float(exact_score(theta, *data, order))
    mean, sd = map(np.asarray, exact_map(theta, *data, order))
    rows = []
    for a_day in PER_DAY:
        Z = states(WINTER, a_day)
        for kind, way in ("states", with_states), ("values", with_values):
            if kind == "values" and len(Z) > MOST_VALUES:
                continue
            score, m, s = way(theta, Z, *data, order)
            m, s = np.asarray(m), np.asarray(s)
            rows.append(
                dict(
                    kernel=NAMES[order],
                    kind=kind,
                    a_day=a_day,
                    spacing=float(1 / a_day / jnp.exp(theta[1])),
                    inducing=len(Z),
                    nats=best - float(score),
                    mean_error=np.sqrt(np.mean((m - mean) ** 2)),
                    sd_ratio=np.mean(s / sd),
                    exact_sd=sd.mean(),
                )
            )
            print(rows[-1], flush=True)
    return rows


def refit(a_day):
    data, Z = winter(), states(WINTER, a_day)
    theta, score = maximise(
        lambda theta, *data: plain(theta, Z, *data).bound,
        [*STARTS[1], np.log(0.54), 0.3],
        data,
    )
    exact = float(exact_score(jnp.asarray(theta), *data, 1))
    return dict(
        a_day=a_day,
        inducing=WINTER * a_day + 1,
        bound=score,
        exact_score_there=exact,
        **named(theta),
    )


def averages(minutes):
    """Average y over blocks, and call a block one reading in its middle, with 1/minutes of the noise (10 of the 86,400 minutes are missing)."""
    data, theta = (
        winter(),
        jnp.asarray(
            json.loads((HERE / "fits/exact.json").read_text(encoding="utf-8"))[
                NAMES[1]
            ]["theta"]
        ),
    )
    times, y, seen = data
    mean, sd = map(np.asarray, exact_map(theta, *data, 1))
    count = np.asarray(seen).reshape(-1, minutes).sum(1)
    block = np.where(np.asarray(seen), y, 0).reshape(-1, minutes).sum(1) / np.maximum(
        count, 1
    )
    middle = np.asarray(times).reshape(-1, minutes).mean(1)
    # the smoother at the blocks' middles, then the exact map of the chain between them
    Z = jnp.asarray(middle)
    held = chain(theta, Z, 1).condition(
        jnp.asarray(block), jnp.exp(2 * theta[2]) / minutes, mask=jnp.asarray(count > 0)
    )
    inside = np.linspace(0, len(mean) - 1, 6000).astype(int)
    m, v = held.predict(times[inside])
    return dict(
        minutes=minutes,
        blocks=len(block),
        mean_error=float(np.sqrt(np.mean((np.asarray(m) - mean[inside]) ** 2))),
        sd_ratio=float(np.mean(np.sqrt(np.asarray(v)) / sd[inside])),
    )


def hidden(a_day):
    """Hide 12 hours in every 96, and guess the mean of each hidden hour. `a_day` 0 is the exact filter.

    The four settings come from all 60 days, the hidden hours included, for every way alike.
    """
    (times, y, seen), order = winter(), 1
    theta = jnp.asarray(
        json.loads((HERE / "fits/exact.json").read_text(encoding="utf-8"))[
            NAMES[order]
        ]["theta"]
    )
    out = (np.asarray(times) % 4 >= 2.0) & (np.asarray(times) % 4 < 2.5)
    data = times, y, seen & ~out
    if a_day:
        _, mean, sd = with_states(theta, states(WINTER, a_day), *data, order)
    else:
        mean, sd = exact_map(theta, *data, order)
    mean, sd, y, use = (np.asarray(a).reshape(-1, 60) for a in (mean, sd, y, seen))
    whole = out.reshape(-1, 60)[:, 0] & use.all(1)
    miss = (y.mean(1) - mean.mean(1))[whole]
    bar = np.sqrt(sd.mean(1) ** 2 + np.exp(2 * float(theta[2])) / 60)[whole]
    return dict(
        a_day=a_day,
        pieces=int(WINTER / 4),
        hours=int(whole.sum()),
        error=np.sqrt(np.mean(miss**2)),
        inside=np.mean(np.abs(miss) < 2 * bar),
    )


if __name__ == "__main__":
    folder = HERE / "fits"
    folder.mkdir(exist_ok=True)
    wanted = sys.argv[1:] or ["exact", "spacing", "refit", "averages", "hidden"]
    with ProcessPoolExecutor(
        3, mp_context=get_context("spawn"), initializer=one_core
    ) as pool:
        if "exact" in wanted:
            found = dict(zip(NAMES, pool.map(exact_fit, range(3)), strict=True))
            (folder / "exact.json").write_text(
                json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8"
            )
            print(json.dumps(found, indent=1, ensure_ascii=False))
        if "spacing" in wanted:
            table = pd.DataFrame(
                [row for rows in pool.map(spacing, range(3)) for row in rows]
            )
            table.to_csv(folder / "spacing.csv", index=False, float_format="%.6g")
            print(table.to_string())
        if "refit" in wanted:
            table = pd.DataFrame(pool.map(refit, A_DAY))
            table.to_csv(folder / "refit.csv", index=False, float_format="%.6g")
            print(table.to_string())
        if "averages" in wanted:
            table = pd.DataFrame(pool.map(averages, AVERAGES))
            table.to_csv(folder / "averages.csv", index=False, float_format="%.6g")
            print(table.to_string())
        if "hidden" in wanted:
            table = pd.DataFrame(pool.map(hidden, (0, *A_DAY)))
            table.to_csv(folder / "hidden.csv", index=False, float_format="%.6g")
            print(table.to_string())
