"""The numbers of page 9.2: the frequencies of a kernel, found by the gradient of a held-out error. Four minutes.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python fit.py
"""

import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
A_DAY = 24 // read_settings(HERE / "fetch_data.py")["every"]  # readings
# speeds of the main tides, degrees an hour (Schureman, 1958)
TIDES = dict(M2=28.9841042, S2=30.0, N2=28.4397295, K1=15.0410686, O1=13.9430356)
MORE = dict(P1=14.9589314, Q1=13.3986609, K2=30.0821373, M4=57.9682084, M6=86.9523127)
CYCLES = {k: v * 24 / 360 for k, v in (TIDES | MORE).items()}  # a day


def window(first):
    with np.load(HERE / "data/tide.npz") as f:
        height = f["height"][
            first * A_DAY : (first + CONFIG["learn"] + CONFIG["test"]) * A_DAY
        ]
    n = CONFIG["learn"] * A_DAY
    mean = height[:n].mean()
    day = np.arange(len(height)) / A_DAY
    return day[:n], height[:n] - mean, day[n:], height[n:] - mean


# ---- the kernel: a sum of bumps in the spectrum
def mixture(lag, dials, bumps):
    """Σ w exp(−(2π v τ)²/2) cos(2π μ τ), from log w, μ, log v and the log of the ridge."""
    weight, middle, width = (
        jnp.exp(dials[:bumps]),
        dials[bumps : 2 * bumps],
        jnp.exp(dials[2 * bumps : 3 * bumps]),
    )
    turns = 2 * jnp.pi * lag[..., None]
    return (weight * jnp.exp(-((turns * width) ** 2) / 2) * jnp.cos(turns * middle)).sum(-1)  # fmt: skip


def bell(lag, dials, bumps):
    """The plain RBF, from log s², log ℓ and the log of the ridge."""
    return jnp.exp(dials[0] - (lag / jnp.exp(dials[1])) ** 2 / 2)


KERNELS = dict(mixture=mixture, bell=bell)


@partial(jax.jit, static_argnames=("kind", "bumps", "block"))
def held_out(dials, kind, bumps, block, t, y):
    """The error when one block of days after the other is left out, from one inverse."""
    K = KERNELS[kind](t[:, None] - t, dials, bumps)
    inverse = jnp.linalg.inv(K + jnp.exp(dials[-1]) * jnp.eye(len(y)))
    alpha = inverse @ y
    rows = jnp.arange(len(y)).reshape(-1, block * A_DAY)
    blocks = inverse[rows[:, :, None], rows[:, None, :]]
    return jnp.sqrt((jnp.linalg.solve(blocks, alpha[rows][..., None]) ** 2).mean())


slope = partial(jax.jit, static_argnames=("kind", "bumps", "block"))(
    jax.value_and_grad(held_out)
)


def forecast(dials, kind, bumps, t, y, new):
    dials = jnp.asarray(dials)
    A = KERNELS[kind](t[:, None] - t, dials, bumps) + jnp.exp(dials[-1]) * jnp.eye(len(y))  # fmt: skip
    weights = jnp.linalg.solve(A, y)
    return np.asarray(KERNELS[kind](new[:, None] - t, dials, bumps) @ weights)


# ---- where to start
def periodogram(y):
    """Frequencies [cycles a day] and amplitudes [m], with a smooth window and finer steps than the record gives."""
    n = len(y)
    size = np.abs(np.fft.rfft(y * np.hanning(n), 8 * n)) * 4 / n
    return np.fft.rfftfreq(8 * n, 1 / A_DAY), size


def peaks(y, many):
    f, size = periodogram(y)
    top = np.flatnonzero((size[1:-1] > size[:-2]) & (size[1:-1] > size[2:])) + 1
    top = top[f[top] > CONFIG["slowest"]]
    top = top[np.argsort(-size[top])][:many]
    return f[top], size[top]


def start(y, bumps):
    middle, size = peaks(y, bumps)
    weight = 2 * np.log(size / size[0]) + np.log(CONFIG["weight"])
    return np.r_[
        weight,
        middle,
        np.full(bumps, np.log(CONFIG["width"])),
        np.log(CONFIG["ridge"]),
    ]


def limits(bumps):
    weight, width, ridge = (
        tuple(np.log(CONFIG[k])) for k in ("weights", "widths", "ridges")
    )
    return [weight] * bumps + [(0, A_DAY / 2)] * bumps + [width] * bumps + [ridge]


def learn(first_dials, bounds, kind, bumps, block, t, y, free=None):
    """L-BFGS on the dials, or only on those with a True in `free`."""
    free = np.ones(len(first_dials), bool) if free is None else free
    dials, solves = np.array(first_dials, float), 0

    def both(some):
        nonlocal solves
        solves += 1
        dials[free] = some
        value, change = slope(jnp.asarray(dials), kind, bumps, block, t, y)
        return float(value), np.asarray(change)[free]

    found = minimize(
        both,
        dials[free],
        jac=True,
        method="L-BFGS-B",
        bounds=[b for b, k in zip(bounds, free, strict=True) if k],
        options=dict(maxiter=CONFIG["steps"]),
    )
    dials[free] = found.x
    return dials.copy(), float(found.fun), solves


def known(t, y, new):
    """Least squares on ten tides whose frequencies are known from astronomy."""
    turns = 2 * np.pi * np.array(list(CYCLES.values()))
    waves = lambda t: np.concatenate(
        [np.cos(t[:, None] * turns), np.sin(t[:, None] * turns)], 1
    )
    W = waves(t)
    return waves(new) @ np.linalg.solve(
        W.T @ W + CONFIG["known_ridge"] * np.eye(W.shape[1]), W.T @ y
    )


def fortnights(errors):
    """The error in each of the first four fortnights; what comes after them is not judged."""
    return [rms(e) for e in errors[: 4 * 14 * A_DAY].reshape(4, -1)]


def job(way, first, bumps, seed):
    """One way to choose the dials, on one window."""
    began = time.perf_counter()
    t, y, new, truth = window(first)
    kind, block, dials, value, solves = "mixture", CONFIG["block"], None, None, 0
    if way == "mean":
        guess = np.zeros(len(new))
    elif way == "known":
        guess = known(t, y, new)
    else:
        if way == "bell":
            kind, bumps = "bell", 1
            first_dials = np.log([CONFIG["plain"]["weight"], CONFIG["plain"]["length"], CONFIG["ridge"]])  # fmt: skip
            bounds = [tuple(np.log(CONFIG[k])) for k in ("weights", "lengths", "ridges")]  # fmt: skip
        else:
            first_dials, bounds = start(y, bumps), limits(bumps)
        if way == "random":
            rng = np.random.default_rng(seed)
            first_dials = np.r_[
                np.full(bumps, np.log(CONFIG["weight"])),
                rng.uniform(0, A_DAY / 2, bumps),
                np.full(bumps, np.log(CONFIG["random"]["width"])),
                np.log(CONFIG["ridge"]),
            ]
        if way == "short":
            block = CONFIG["short_block"]
        if way == "start":
            dials = first_dials
            value = float(held_out(jnp.asarray(dials), kind, bumps, block, t, y))
        else:
            # only the weights and the ridge, or everything
            free = np.ones(len(first_dials), bool)
            if way == "weights":
                free[bumps : 3 * bumps] = False
            dials, value, solves = learn(first_dials, bounds, kind, bumps, block, t, y, free)  # fmt: skip
        guess = forecast(dials, kind, bumps, t, y, new)
    return dict(
        way=way,
        first=first,
        bumps=bumps,
        said=value,
        error=rms((guess - truth)[: 4 * 14 * A_DAY]),
        solves=solves,
        seconds=time.perf_counter() - began,
        parts=fortnights(guess - truth),
        dials=None if dials is None else np.asarray(dials).tolist(),
        guess=np.round(guess, 4).tolist(),
    )


if __name__ == "__main__":
    began = time.perf_counter()
    main, windows = CONFIG["bumps"], CONFIG["windows"]
    ways = ("mean", "known", "bell", "start", "weights", "all", "short")
    tasks = [(way, first, main, 0) for way in ways for first in windows]
    tasks += [("all", windows[0], q, 0) for q in CONFIG["several"] if q != main]
    tasks += [
        ("random", windows[0], CONFIG["random"]["bumps"], seed)
        for seed in range(CONFIG["random"]["starts"])
    ]
    said = dict(jobs=run_jobs(job, tasks))
    for way in ways:
        got = [
            g
            for g in said["jobs"]
            if g["way"] == way and (way == "bell" or g["bumps"] == main)
        ]
        print(way, np.round(np.mean([[g["error"], *g["parts"]] for g in got], 0), 3), [round(g["error"], 3) for g in got])  # fmt: skip
    # the error along the frequency of the strongest bump, with everything else as learned
    t, y, *_ = window(windows[0])
    best = next(g for g in said["jobs"] if g["way"] == "all" and g["bumps"] == main and g["first"] == windows[0])  # fmt: skip
    dials, needle = np.array(best["dials"]), CONFIG["needle"]
    # that is the one closest to the main tide of the moon
    strongest = main + int(np.argmin(np.abs(dials[main : 2 * main] - CYCLES["M2"])))
    middles = np.linspace(needle["from"], needle["to"], needle["values"])
    said["needle"] = dict(
        frequency=middles.tolist(),
        error=[
            float(
                held_out(
                    jnp.asarray(dials).at[strongest].set(m),
                    "mixture",
                    main,
                    CONFIG["block"],
                    t,
                    y,
                )
            )  # fmt: skip
            for m in middles
        ],
        learned=float(dials[strongest]),
    )
    f, size = periodogram(y)
    said["spectrum"] = dict(frequency=f.tolist(), size=size.tolist())
    said["peaks"] = [v.tolist() for v in peaks(y, main)]
    said["tides"] = CYCLES
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/fit.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"], 1), "s, on several cores;", round(sum(g["seconds"] for g in said["jobs"]), 1), "s of fitting")  # fmt: skip
