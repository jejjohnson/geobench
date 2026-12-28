"""The numbers of page 9.1: the lengths of a kernel, found by the gradient of a held-out error. Four minutes.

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

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
LOW, HIGH = np.log(CONFIG["lengths"])
RIDGES = np.log(CONFIG["ridges"])
# the inputs and their units: east and north [1000 km], day of the campaign [10 days], hour of the day [10 h]
EAST_WEST = 0.1112  # 1000 km in a degree, along the equator
# which dial each length follows; None is a length without end, so the input is left out
SETS = {
    "one length": (0, 0, None, None),
    "two": (0, 1, None, None),
    "and time": (0, 1, 2, None),
    "and the hour": (0, 1, 2, 3),
}
FOREVER = np.log(1e6)


def inputs(d):
    return np.stack(
        [
            (d["lon"] - 210) * EAST_WEST,
            d["lat"] * EAST_WEST,
            d["day"] / 10,
            (d["day"] % 1) * 2.4,
        ],
        1,
    )


def floats():
    with np.load(HERE / "data/floats.npz") as f:
        return {k: f[k] for k in f.files}


def split(d, seed, learn):
    """Rows to learn from, sorted by float, and the rows of whole hidden floats."""
    rng = np.random.default_rng(seed)
    hidden = np.isin(
        d["number"], rng.permutation(np.unique(d["number"]))[: CONFIG["hidden"]]
    )
    rows = rng.choice(np.flatnonzero(~hidden), learn, replace=False)
    return rows[np.argsort(d["number"][rows], kind="stable")], np.flatnonzero(hidden)


def groups(numbers):
    """The rows of each float, one line a float, −1 where a line is longer than the float's list."""
    _, first, many = np.unique(numbers, return_index=True, return_counts=True)
    step = np.arange(many.max())
    return np.where(step < many[:, None], first[:, None] + step, -1)


def matern(A, B, logs):
    A, B = A / jnp.exp(logs), B / jnp.exp(logs)
    far = ((A[:, None] - B[None]) ** 2).sum(-1)
    # the small number keeps the slope of the root finite where two points are the same
    r = jnp.sqrt(3 * jnp.maximum(far, 1e-30))
    return (1 + r) * jnp.exp(-r)


def spread_out(dials, which):
    """The four logarithms of the lengths, and that of the ridge, from the free dials."""
    logs = [FOREVER if i is None else dials[i] for i in which]
    return jnp.stack([jnp.asarray(v, float) for v in logs]), dials[-1]


@partial(jax.jit, static_argnames="which")
def held_out(dials, which, X, y, rows):
    """The error of each float's readings when that float is left out, from one inverse: e = (A⁻¹)_bb⁻¹ α_b."""
    logs, ridge = spread_out(dials, which)
    inverse = jnp.linalg.inv(matern(X, X, logs) + jnp.exp(ridge) * jnp.eye(len(y)))
    alpha, there = inverse @ y, rows >= 0
    blocks = inverse[rows[:, :, None], rows[:, None, :]]
    blocks = jnp.where(there[:, :, None] & there[:, None, :], blocks, 0)
    blocks += jnp.eye(rows.shape[1]) * ~there[:, :, None]
    errors = jnp.linalg.solve(blocks, (alpha[rows] * there)[..., None])
    return jnp.sqrt((errors**2).sum() / len(y))


slope = partial(jax.jit, static_argnames="which")(jax.value_and_grad(held_out))


def learn(which, X, y, rows, start=None):
    """L-BFGS on the logarithms of the dials."""
    many = 2 + max(i for i in which if i is not None)
    if start is None:
        start = [np.log(CONFIG["start"])] * (many - 1) + [np.log(CONFIG["ridge"])]
    seen = []

    def both(dials):
        value, change = slope(jnp.asarray(dials), which, X, y, rows)
        seen.append((float(value), np.asarray(dials).tolist()))
        return float(value), np.asarray(change)

    limits = [(LOW, HIGH)] * (many - 1) + [tuple(RIDGES)]
    found = minimize(both, start, jac=True, method="L-BFGS-B", bounds=limits)
    return found.x, float(found.fun), seen


def predict(dials, which, X, y, new):
    logs, ridge = spread_out(jnp.asarray(dials), which)
    A = matern(X, X, logs) + jnp.exp(ridge) * jnp.eye(len(y))
    weights = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), y - y.mean())
    return np.asarray(matern(new, X, logs) @ weights + y.mean())


def case(d, X, seed, many):
    rows, hidden = split(d, [CONFIG["learn"], seed], many)
    y = d["temperature"][rows]
    return X[rows], y, groups(d["number"][rows]), X[hidden], d["temperature"][hidden]


def named(dials, which):
    logs, ridge = spread_out(jnp.asarray(dials), which)
    return dict(lengths=np.exp(np.asarray(logs)).tolist(), ridge=float(np.exp(ridge)))


def judged(which, data, rows):
    A, y, by_float, new, truth = data
    dials, value, seen = learn(which, A, y - y.mean(), rows)
    guess = predict(dials, which, A, y, new)
    return dict(
        said=value,
        hidden=rms(guess - truth),
        solves=len(seen),
        dials=dials.tolist(),
        **named(dials, which),
    )


if __name__ == "__main__":
    began, clock = time.perf_counter(), {}
    d = floats()
    X, said = inputs(d), {}

    def lap(name):
        clock[name] = time.perf_counter() - began - sum(clock.values())
        print(name, round(clock[name], 1), "s", flush=True)

    # four sets of dials
    said["sets"] = {name: [] for name in SETS}
    for seed in range(CONFIG["draws"]):
        data = case(d, X, seed, CONFIG["learn"])
        for name, which in SETS.items():
            said["sets"][name].append(judged(which, data, data[2]))
        # the same dials, when only single profiles are left out and not whole floats
        alone = np.arange(len(data[1]))[:, None]
        said.setdefault("alone", []).append(judged(SETS["and time"], data, alone))
        said.setdefault("guess", []).append(rms(data[4] - data[1].mean()))
    for name in said["sets"]:
        got = said["sets"][name]
        print(
            name,
            {k: round(np.mean([g[k] for g in got]), 3) for k in ("said", "hidden")},
            np.round(np.mean([g["lengths"] for g in got], 0), 2),
        )
    print(
        "alone",
        {
            k: round(np.mean([g[k] for g in said["alone"]]), 3)
            for k in ("said", "hidden")
        },
        "mean",
        np.mean(said["guess"]),
    )
    lap("sets")

    # the surface over two lengths, with the ridge that belongs to the best place
    A, y, rows, new, truth = case(d, X, 0, CONFIG["learn"])
    y0, two, shown = y - y.mean(), SETS["two"], CONFIG["shown"]
    ridge = said["sets"]["two"][0]["dials"][-1]
    axes = [np.geomspace(*shown[k], shown["cells"]) for k in ("east", "north")]
    said["surface"] = dict(
        east=axes[0].tolist(),
        north=axes[1].tolist(),
        ridge=float(np.exp(ridge)),
        errors=[
            [
                float(held_out(jnp.array([a, b, ridge]), two, A, y0, rows))
                for a in np.log(axes[0])
            ]
            for b in np.log(axes[1])
        ],
    )
    walks = []
    for start in shown["from"]:

        def both(p):
            value, change = slope(jnp.array([*p, ridge]), two, A, y0, rows)
            return float(value), np.asarray(change)[:2]

        path = [np.log(start)]
        minimize(
            both,
            path[0],
            jac=True,
            method="L-BFGS-B",
            bounds=[tuple(np.log(shown[k])) for k in ("east", "north")],
            callback=lambda p, path=path: path.append(p.copy()),
        )
        walks.append([[*np.exp(p).tolist(), both(p)[0]] for p in path])
    said["walks"] = walks
    lap("surface")

    # the race: the gradient from random starts against random guesses, over all five dials
    every, rng = SETS["and the hour"], np.random.default_rng(CONFIG["race_seed"])
    said["race"] = dict(gradient=[], guesses=[])
    middle = np.log([CONFIG["start"]] * 4 + [CONFIG["ridge"]])
    for _ in range(CONFIG["starts"]):
        _, _, seen = learn(
            every, A, y0, rows, middle + CONFIG["spread"] * rng.normal(size=5)
        )
        said["race"]["gradient"].append([v for v, _ in seen])
    box = CONFIG["guessed"]
    low, high = np.log([box["lengths"]] * 4 + [box["ridges"]]).T
    for _ in range(CONFIG["guesses"]):
        dials = jnp.asarray(rng.uniform(low, high))
        said["race"]["guesses"].append(float(held_out(dials, every, A, y0, rows)))
    clocks = {}
    for name, call in (("error", held_out), ("slope", slope)):
        jax.block_until_ready(call(jnp.asarray(middle), every, A, y0, rows))
        t = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(call(jnp.asarray(middle), every, A, y0, rows))
        clocks[name] = (time.perf_counter() - t) / 5
    said["race"]["seconds"] = clocks
    print(
        clocks,
        [round(min(g), 4) for g in said["race"]["gradient"]],
        min(said["race"]["guesses"]),
    )
    lap("race")

    # how many profiles the dials need
    said["counts"] = {}
    for many in CONFIG["counts"]:
        said["counts"][many] = {name: [] for name in SETS}
        for seed in range(CONFIG["many"]):
            data = case(d, X, 100 + seed, many)
            for name in SETS:
                got = judged(SETS[name], data, data[2])
                said["counts"][many][name].append([got["said"], got["hidden"]])
        print(
            many,
            {
                k: np.round(np.mean(v, 0), 3).tolist()
                for k, v in said["counts"][many].items()
            },
            flush=True,
        )
    lap("counts")

    # the maps
    place = dict(
        lon=d["map_lon"].ravel(),
        lat=d["map_lat"].ravel(),
        day=np.full(d["map_lon"].size, float(CONFIG["day"])),
    )
    said["maps"] = {
        name: np.round(
            predict(
                said["sets"][name][0]["dials"], SETS[name], A, y, inputs(place)
            ),
            2,
        ).tolist()
        for name in ("one length", "two")
    }
    rows, hidden = split(d, [CONFIG["learn"], 0], CONFIG["learn"])
    said["learned"] = rows.tolist()
    # profiles for the page's code: whole floats on each side
    rng = np.random.default_rng(CONFIG["carried_seed"])
    order = rng.permutation(np.unique(d["number"]))
    half = np.isin(d["number"], order[: len(order) // 2])
    said["page"] = [
        np.sort(
            rng.choice(np.flatnonzero(m), CONFIG["carried"], replace=False)
        ).tolist()
        for m in (half, ~half)
    ]
    said["seconds"] = clock
    (HERE / "fits/fit.json").write_text(json.dumps(said) + "\n")
    print(round(sum(clock.values()), 1), "s")
