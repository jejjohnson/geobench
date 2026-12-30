"""The fits behind the figures: the exact map, and the three ways to do less work than it takes.

    pixi run dvc repro reports/gp-three-approximations/dvc.yaml:fit

Everything is worked out with numpy and against the exact answer, which 3,990 readings still allow.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
SETTINGS = CONFIG["settings"]  # cm, km, days, cm: the best, rounded
DAY = CONFIG["day"]  # the day of the maps
EAST, NORTH = (
    np.linspace(*CONFIG["east"]),
    np.linspace(*CONFIG["north"]),
)  # km, 12.5 km apart
STEPS = CONFIG["steps"]  # of the solver
RANK = CONFIG["rank"]  # places the preconditioner looks at
NEIGHBOURS = CONFIG["neighbours"]
BUOYS = CONFIG["buoys"]
SEED = CONFIG["seed"]


def covariance(one, two, settings, parts=False):
    """Covariance of the heights at (km east, km north, day), and what its gradient needs."""
    sd, length, memory = settings
    a = (
        np.sqrt(
            np.maximum(sum((one[:, None, i] - two[None, :, i]) ** 2 for i in (0, 1)), 0)
        )
        * 3**0.5
        / length
    )
    b = np.abs(one[:, None, 2] - two[None, :, 2]) / memory
    k = sd**2 * np.exp(-a - b)
    return (k * (1 + a), k * a**2, k * (1 + a) * b) if parts else k * (1 + a)


def score_and_slope(logs, x, y):
    """Minus log p(y), and its gradient in the logarithms of the four settings."""
    sd, length, memory, noise = np.exp(logs)
    k, by_length, by_memory = covariance(x, x, (sd, length, memory), parts=True)
    factor = cho_factor(k + noise**2 * np.eye(len(y)), lower=True, overwrite_a=True)
    alpha, inverse = cho_solve(factor, y), cho_solve(factor, np.eye(len(y)))
    slope = [
        0.5 * (alpha @ d @ alpha - np.sum(inverse * d))
        for d in (2 * k, by_length, by_memory)
    ]
    slope.append(noise**2 * (alpha @ alpha - np.trace(inverse)))
    value = (
        -0.5 * y @ alpha
        - np.log(np.diag(factor[0])).sum()
        - 0.5 * len(y) * np.log(2 * np.pi)
    )
    return -value, -np.array(slope)


def pivots(x, settings, count):
    """The `count` readings to look at first: always the one the others so far say least about."""
    left, chosen, rows = (
        np.full(len(x), settings[0] ** 2),
        [],
        np.empty((count, len(x))),
    )
    for i in range(count):
        p = int(np.argmax(left))
        row = covariance(x[[p]], x, settings)[0] - rows[:i, p] @ rows[:i]
        rows[i] = row / np.sqrt(row[p])
        left = np.maximum(left - rows[i] ** 2, 0)
        left[p] = -1
        chosen.append(p)
    return np.array(chosen), rows.T


def conjugate_gradients(a, y, steps, precondition=lambda r: r):
    """Every guess at A⁻¹ y on the way, and its relative residual."""
    guess, r = np.zeros_like(y), y.copy()
    z = precondition(r)
    p, rz, guesses, residuals = z, r @ z, [guess], [1.0]
    for _ in range(steps):
        ap = a @ p
        step = rz / (p @ ap)
        guess, r = guess + step * p, r - step * ap
        z = precondition(r)
        rz, before = r @ z, rz
        p = z + rz / before * p
        guesses.append(guess)
        residuals.append(np.linalg.norm(r) / np.linalg.norm(y))
    return np.array(guesses), np.array(residuals)


def by_neighbours(near, there, targets, noise, settings, x, y):
    """Mean and variance of each target from its own few readings, `near` (target, m)."""
    sub = x[near]
    k = np.stack([covariance(s, s, settings) for s in sub]) + noise**2 * np.eye(
        near.shape[1]
    )
    c = np.stack([covariance(s, t[None], settings)[:, 0] for s, t in zip(sub, there)])
    w = np.linalg.solve(k, c[..., None])[..., 0]
    return np.sum(w * y[near], 1), settings[0] ** 2 - np.sum(w * c, 1)


def with_buoys(x, y, z, there, settings, noise, changed_model):
    """The score and the map from inducing points `z`: FITC if the model is changed, VFE if not."""
    s2, sd2 = noise**2, settings[0] ** 2
    low = cholesky(covariance(z, z, settings) + 1e-6 * np.eye(len(z)), lower=True)
    v = solve_triangular(low, covariance(z, x, settings), lower=True)
    missed = np.maximum(sd2 - np.sum(v * v, 0), 0)
    d = missed + s2 if changed_model else np.full(len(y), s2)
    b = cholesky(np.eye(len(z)) + (v / d) @ v.T, lower=True)
    c = solve_triangular(b, v @ (y / d), lower=True)
    value = -0.5 * (
        np.sum(y * y / d)
        - c @ c
        + np.log(d).sum()
        + 2 * np.log(np.diag(b)).sum()
        + len(y) * np.log(2 * np.pi)
    )
    if not changed_model:
        value -= missed.sum() / (2 * s2)
    w = solve_triangular(low, covariance(z, there, settings), lower=True)
    u = solve_triangular(b, w, lower=True)
    return value, u.T @ c, np.sqrt(sd2 - np.sum(w * w, 0) + np.sum(u * u, 0))


if __name__ == "__main__":
    table = pd.read_csv(HERE / "data/tracks.csv")
    x, mean_height = (
        table[["east_km", "north_km", "day"]].to_numpy(),
        table["height_cm"].mean(),
    )
    y, n = table["height_cm"].to_numpy() - mean_height, len(table)
    (HERE / "fits").mkdir(exist_ok=True)

    run = minimize(
        score_and_slope,
        np.log(list(SETTINGS.values())),
        args=(x, y),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=8),
    )
    print("best settings", np.exp(run.x), "score", -run.fun)
    *settings, noise = SETTINGS.values()

    # exact
    east, north = np.meshgrid(EAST, NORTH)
    there = np.stack([east.ravel(), north.ravel(), np.full(east.size, DAY)], 1)
    a, cross = (
        covariance(x, x, settings) + noise**2 * np.eye(n),
        covariance(there, x, settings),
    )
    factor = cho_factor(a, lower=True)
    alpha, logdet = cho_solve(factor, y), 2 * np.log(np.diag(factor[0])).sum()
    exact = cross @ alpha
    sd = np.sqrt(
        settings[0] ** 2
        - np.sum(solve_triangular(factor[0], cross.T, lower=True) ** 2, 0)
    )
    score = -0.5 * (y @ alpha + logdet + n * np.log(2 * np.pi))
    print(
        "score",
        score,
        "misfit",
        -0.5 * y @ alpha,
        "volume",
        -0.5 * logdet,
        "mean sd",
        sd.mean(),
    )
    out = dict(x=x, y=y, mean_height=mean_height, satellite=table["satellite"].to_numpy(str), track=table["track"].to_numpy(),
        settings=np.array(list(SETTINGS.values())), best=np.r_[np.exp(run.x), -run.fun], exact=exact, exact_sd=sd, score=score, logdet=logdet)  # fmt: skip

    def off(m):
        return np.sqrt(np.mean((m - exact) ** 2, axis=-1))

    # 1. the solver
    first, rows = pivots(x, settings, max(BUOYS))
    low = rows[:, :RANK]
    inner = cho_factor(noise**2 * np.eye(RANK) + low.T @ low)
    ways = {
        "plain": lambda r: r,
        "ready": lambda r: (r - low @ cho_solve(inner, low.T @ r)) / noise**2,
    }
    for name, precondition in ways.items():
        guesses, residuals = conjugate_gradients(a, y, 150, precondition)
        maps = guesses @ cross.T
        out |= {
            f"{name}_residual": residuals,
            f"{name}_off": off(maps),
            f"{name}_maps": maps[list(STEPS)],
        }
        print(
            name,
            "steps to 1e-2, 1e-4, 1e-6:",
            [int(np.argmax(residuals < t)) for t in (1e-2, 1e-4, 1e-6)],
            "off",
            off(maps[list(STEPS)]).round(3),
        )

    # 2. the model: each reading listens to its nearest few before it, in a random order
    order = np.random.default_rng(SEED).permutation(n)
    xo, yo = x[order], y[order]
    k = covariance(xo, xo, settings)
    most = max(NEIGHBOURS)
    before = [np.argsort(-k[i, :i], kind="stable")[:most] for i in range(n)]
    closest = np.argsort(-cross, axis=1, kind="stable")[:, :most]
    rows = []
    for m in NEIGHBOURS:
        mean, var = np.zeros(n), np.full(n, settings[0] ** 2)
        for i in range(1, m):
            c = before[i]
            w = np.linalg.solve(k[np.ix_(c, c)] + noise**2 * np.eye(len(c)), k[c, i])
            mean[i], var[i] = w @ yo[c], settings[0] ** 2 - w @ k[c, i]
        near = np.stack([b[:m] for b in before[m:]])
        mean[m:], var[m:] = by_neighbours(near, xo[m:], None, noise, settings, xo, yo)
        s = var + noise**2
        value = -0.5 * np.sum((yo - mean) ** 2 / s + np.log(2 * np.pi * s))
        there_mean, there_var = by_neighbours(
            closest[:, :m], there, None, noise, settings, x, y
        )
        rows.append(
            (value, 0.5 * (np.log(s).sum() - logdet), there_mean, np.sqrt(there_var))
        )
        print(
            "neighbours",
            m,
            "score",
            value,
            "KL",
            rows[-1][1],
            "off",
            off(there_mean),
            "sd",
            rows[-1][3].mean(),
        )
    out |= dict(
        near_score=[r[0] for r in rows],
        near_kl=[r[1] for r in rows],
        near_maps=[r[2] for r in rows],
        near_sd=[r[3] for r in rows],
    )

    # 3. the posterior: buoys, and the same buoys as a change of the model
    for name, changed in (("vfe", False), ("fitc", True)):
        rows = [
            with_buoys(x, y, x[first[:m]], there, settings, noise, changed)
            for m in BUOYS
        ]
        out |= {
            f"{name}_score": [r[0] for r in rows],
            f"{name}_maps": [r[1] for r in rows],
            f"{name}_sd": [r[2] for r in rows],
        }
        for m, r in zip(BUOYS, rows):
            print(
                name,
                m,
                "score",
                r[0],
                "gap",
                score - r[0],
                "off",
                off(r[1]),
                "sd",
                r[2].mean(),
            )
    out |= dict(buoys=first, steps=STEPS, neighbours=NEIGHBOURS, buoy_counts=BUOYS)
    np.savez(
        HERE / "fits/maps.npz",
        **{
            key: np.asarray(v, np.float32)
            if key.endswith(("_maps", "_sd"))
            else np.asarray(v)
            for key, v in out.items()
        },
    )
