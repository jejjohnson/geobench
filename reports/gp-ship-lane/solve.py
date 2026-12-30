"""Everything that solves with the 138,770 readings, in float32. Each part runs alone and prints as it goes.

python reports/gp-ship-lane/solve.py race month     # which method has a good map first (fits/race_month.json, about 35 minutes)
python reports/gp-ship-lane/solve.py race days
python reports/gp-ship-lane/solve.py more days      # prepared with four times as many readings (fits/more_days.json, five minutes)
python reports/gp-ship-lane/solve.py lane month     # 64 maps by Matheron's rule (fits/lane_month.npz, about 40 minutes)
python reports/gp-ship-lane/solve.py lane days
"""

import json
import sys
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import jax.random as jr
import model
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FITS = model.HERE / "fits"
ROWS, PASSES, MOMENTUM = CONFIG["rows"], CONFIG["passes"], CONFIG["momentum"]
LANDMARKS, MORE = (
    CONFIG["landmarks"],
    CONFIG["more"],
)  # readings whose columns prepare conjugate gradients
SAMPLES, WAVES = CONFIG["samples"], CONFIG["waves"]
SQUARE, ENOUGH = (
    CONFIG["square"],
    CONFIG["enough"],
)  # km; pixels that a square of a hidden day needs
SEED_ROWS, SEED_DRAWS = (
    CONFIG["seed_rows"],
    CONFIG["seed_draws"],
)  # the order of the rows; the draws of the prior
CELLS = CONFIG["cells"]  # degrees, of the simple means


def settings(which):
    theta = json.loads((FITS / "settings.json").read_text())[which]
    return {k: v for k, v in theta.items() if k != "score"}


def grid():
    """The middle of every 0.1° square of the box, row by row from the south, (2400, 2)."""
    east, north = np.meshgrid(
        (np.arange(60) + 0.5) / 10 * model.EAST,
        (np.arange(40) + 0.5) / 10 * model.NORTH,
    )
    return np.c_[east.ravel(), north.ravel()]


def hidden_squares(hidden):
    """The hidden days as means over squares: their middle, their mean, how many pixels and the day."""
    i, j = (hidden.x[:, :2] // SQUARE).astype(int).T
    key = (hidden.x[:, 2] * 10_000 + 100 * j + i).astype(int)
    keys, where, count = np.unique(key, return_inverse=True, return_counts=True)
    at = np.stack([np.bincount(where, hidden.x[:, d]) / count for d in (0, 1)], 1)
    keep = count >= ENOUGH
    return (
        at[keep],
        (np.bincount(where, hidden.y) / count)[keep],
        count[keep],
        keys[keep] // 10_000,
    )


# --- the race


def product(theta, x):
    """(K + noise² I) V, a block of rows at a time."""

    @jax.jit
    def block(rows, V):
        return model.kernel(theta, x[rows], x) @ V

    def times(V):
        V = jnp.asarray(V, jnp.float32)
        cut = np.array_split(np.arange(len(x)), len(x) // 1024 + 1)
        return np.concatenate([np.asarray(block(rows, V)) for rows in cut]) + theta[
            "noise"
        ] ** 2 * np.asarray(V)

    return times


def prepare(theta, x, noise, landmarks=LANDMARKS):
    """r → P⁻¹ r with P = K_XZ K_ZZ⁻¹ K_ZX + noise² I, from the columns of a few random readings Z."""
    z = np.random.default_rng(CONFIG["seed_prepare"]).choice(
        len(x), landmarks, replace=False
    )
    C = np.asarray(model.kernel(theta, x, x[z]), float)
    W = C[z] + 1e-4 * theta["size"] ** 2 * np.eye(landmarks)
    inner = cho_factor(noise**2 * W + C.T @ C)
    return lambda r: (r - C @ cho_solve(inner, C.T @ r)) / noise**2


def gradients(times, y, prepares, report, steps=PASSES):
    """Conjugate gradients, plain and prepared, side by side so that both use the same rows. The seconds are those of
    one product with both, and the residual is the one that the method carries along, not a fresh y − A v."""
    names = list(prepares)
    v = np.zeros((len(y), len(names)))
    r = np.repeat(y[:, None], len(names), 1)
    z = np.stack([prepares[name](r[:, k]) for k, name in enumerate(names)], 1)
    s = z.copy()
    for step in range(1, steps + 1):
        begin = time.perf_counter()
        As = times(s).astype(float)
        took = time.perf_counter() - begin
        rz = (r * z).sum(0)
        a = rz / (s * As).sum(0)
        v, r = v + a * s, r - a * As
        z = np.stack([prepares[name](r[:, k]) for k, name in enumerate(names)], 1)
        s = z + (r * z).sum(0) / rz * s
        report(names, step, v, np.linalg.norm(r, axis=0) / np.linalg.norm(y), took)


def descent(theta, x, y, report):
    """`gaussx.stochastic_dual_descent`, written out to look at the average after every pass."""
    N, steps = len(y), -(-len(y) // ROWS)
    share = max(100 / (PASSES * steps), 1 / steps)
    first = gl.stochastic_dual_descent(
        model.system(theta, x[: 40 * ROWS]),
        y[: 40 * ROWS],
        key=jr.key(SEED_ROWS),
        passes=1,
    )
    stride = float(first.step_size)  # from four batches, as the full run would do
    noise = theta["noise"] ** 2

    def step(state, rows):
        v, u, mean = state
        w = v + MOMENTUM * u
        miss = model.kernel(theta, x[rows], x) @ w + noise * w[rows] - y[rows]
        u = (MOMENTUM * u).at[rows].add(-stride * miss)
        v = v + u
        return (v, u, mean + share * (v - mean)), (miss**2).sum()

    @jax.jit
    def one_pass(state, key):
        order = jr.permutation(key, N)
        order = jnp.concatenate([order, order[: steps * ROWS - N]]).reshape(steps, ROWS)
        state, squares = jax.lax.scan(step, state, order)
        return state, jnp.sqrt(squares.mean() / ROWS * N) / jnp.linalg.norm(y)

    state = (jnp.zeros(N, jnp.float32),) * 3
    for done, key in enumerate(jr.split(jr.key(SEED_ROWS), PASSES), 1):
        begin = time.perf_counter()
        state, missing = one_pass(state, key)
        missing = float(missing)
        report(
            ["descent"],
            done,
            np.asarray(state[2])[:, None],
            [missing],
            time.perf_counter() - begin,
        )


def race(which):
    seen, hidden, _ = model.load()
    theta = settings(which)
    # in a random order, so that any 512 neighbours in the list are a random batch
    order = np.random.default_rng(CONFIG["seed_race"]).permutation(len(seen.y))
    x, y = jnp.asarray(seen.x[order], jnp.float32), seen.y[order]
    at, truth, count, _ = hidden_squares(hidden)
    places = jnp.asarray(np.r_[grid(), at], jnp.float32)
    maps, rows = {}, []

    def report(names, done, v, missing, took):
        said = model.to_map(theta, places, x, jnp.asarray(v, jnp.float32))
        for k, name in enumerate(names):
            maps[f"{name}_{done}"] = said[:2400, k].astype(np.float32)
            error = rms(said[2400:, k] - truth)
            rows.append(
                dict(
                    method=name,
                    passes=done,
                    hidden=error,
                    residual=float(missing[k]),
                    seconds=took,
                )
            )
            print(rows[-1], flush=True)

    begin = time.perf_counter()
    prepared = prepare(theta, x, theta["noise"])
    building = time.perf_counter() - begin
    descent(theta, x, jnp.asarray(y, jnp.float32), report)
    gradients(
        product(theta, x), y, {"plain": lambda r: r, "prepared": prepared}, report
    )

    exact = maps[f"prepared_{PASSES}"]
    for row in rows:
        row["off"] = rms(maps[f"{row['method']}_{row['passes']}"] - exact)
    simple = {}
    for cell in CELLS:
        begin = time.perf_counter()
        nx = round(6 / cell)
        where = lambda p: (
            (p[:, 1] / model.NORTH // cell).astype(int) * nx
            + (p[:, 0] / model.EAST // cell).astype(int)
        )  # noqa: B023, E731
        n = np.bincount(where(seen.x), minlength=nx * round(4 / cell))
        mean = np.bincount(where(seen.x), seen.y, len(n)) / np.maximum(n, 1)
        took = time.perf_counter() - begin
        simple[f"{cell:g}"] = dict(hidden=rms(mean[where(at)] - truth), seconds=took)
    zero = rms(truth)
    out = dict(
        squares=len(truth),
        pixels=float(np.median(count)),
        flat=zero,
        building=building,
        simple=simple,
        rows=rows,
    )
    (FITS / f"race_{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(
        FITS / f"maps_{which}.npz",
        **{
            k: v
            for k, v in maps.items()
            if k.split("_")[1] in ("1", "2", "3", "5", "10", "30")
        },
    )


def more(which):
    """The first ten steps of conjugate gradients, prepared with 2,000 readings, against the last map of the race."""
    seen = model.load()[0]
    theta = settings(which)
    order = np.random.default_rng(CONFIG["seed_more"]).permutation(len(seen.y))
    x, places = (
        jnp.asarray(seen.x[order], jnp.float32),
        jnp.asarray(grid(), jnp.float32),
    )
    final, rows = np.load(FITS / f"maps_{which}.npz")[f"prepared_{PASSES}"], []

    def report(names, done, v, missing, took):
        said = model.to_map(theta, places, x, jnp.asarray(v, jnp.float32))[:, 0]
        rows.append(dict(method="more", passes=done, off=rms(said - final)))
        print(rows[-1], flush=True)

    begin = time.perf_counter()
    ready = prepare(theta, x, theta["noise"], MORE)
    building = time.perf_counter() - begin
    gradients(product(theta, x), seen.y[order], {"more": ready}, report, steps=10)
    (FITS / f"more_{which}.json").write_text(
        json.dumps(dict(landmarks=MORE, building=building, rows=rows), indent=1) + "\n"
    )


# --- the lane


def waves(key, reach, x, weights_key, days=None):
    """One draw of a unit Matérn-3/2 field at `x` from random waves; a new field for every day if `days` is given."""
    turn, scale = jr.split(key)
    # the spectrum of a Matérn-3/2 field is Student's t with 3 degrees of freedom
    normal = jr.normal(turn, (WAVES, 2)) / reach
    omega = normal / jnp.sqrt(jr.chisquare(scale, 3.0, (WAVES, 1)) / 3)
    cos, sin = jr.split(weights_key)
    shape = (WAVES,) if days is None else (WAVES, 29)
    phase = x[:, :2] @ omega.T
    a, b = jr.normal(cos, shape), jr.normal(sin, shape)
    if days is None:
        return (jnp.cos(phase) @ a + jnp.sin(phase) @ b) / jnp.sqrt(WAVES)
    day = days.astype(int)
    return (
        jnp.einsum("nw,wn->n", jnp.cos(phase), a[:, day])
        + jnp.einsum("nw,wn->n", jnp.sin(phase), b[:, day])
    ) / jnp.sqrt(WAVES)


def draws(theta, x, places, count, key):
    """Pretend months: f₀ at the places, and the pretend readings that belong to it."""
    cut = 8192
    month = jax.jit(lambda k, at: theta["size"] * waves(k[0], theta["reach"], at, k[1]))
    day = jax.jit(
        lambda k, at: (
            theta["day_size"] * waves(k[2], theta["day_reach"], at, k[3], at[:, 2])
        )
    )

    def one(key):
        k = jr.split(key, 5)
        f = jnp.concatenate([month(k, x[i : i + cut]) for i in range(0, len(x), cut)])
        if "day_size" in theta:
            f = f + jnp.concatenate(
                [day(k, x[i : i + cut]) for i in range(0, len(x), cut)]
            )
        return month(k, places), f + theta["noise"] * jr.normal(k[4], f.shape)

    f0, y0 = zip(*(one(key) for key in jr.split(key, count)), strict=True)
    return jnp.stack(f0), jnp.stack(y0)


def sections():
    """Every 2 km from south to north, at 23 longitudes, (23 · 221, 2)."""
    lon, north = np.arange(0.25, 6, 0.25) * model.EAST, np.arange(1, 443, 2.0)
    return np.stack([np.repeat(lon, len(north)), np.tile(north, len(lon))], 1)


def lane(which):
    seen, hidden, _ = model.load()
    theta = settings(which)
    order = np.random.default_rng(CONFIG["seed_lane"]).permutation(len(seen.y))
    x, y = (
        jnp.asarray(seen.x[order], jnp.float32),
        jnp.asarray(seen.y[order], jnp.float32),
    )
    at = hidden_squares(hidden)[0]
    places = jnp.asarray(np.r_[grid(), sections(), at], jnp.float32)
    f0, y0 = draws(theta, x, places, SAMPLES, jr.key(SEED_DRAWS))
    print("draws", f0.shape, float(f0.std()), float(y0.std()), flush=True)
    solver = gl.StochasticDualDescentSolver(
        jr.key(SEED_ROWS), passes=PASSES, batch_size=ROWS, throw=False
    )
    right = jnp.concatenate([y[None], y - y0])
    begin = time.perf_counter()
    v = jax.jit(
        lambda right: gl.solve_rows(model.system(theta, x), right, solver=solver)
    )(right)
    v.block_until_ready()
    took = time.perf_counter() - begin
    said = model.to_map(theta, places, x, v.T)
    print("solved", took, float(said[:, 0].min()), float(said[:, 0].max()), flush=True)
    np.savez_compressed(
        FITS / f"lane_{which}.npz",
        best=said[:, 0],
        samples=(said[:, 1:].T + np.asarray(f0)).astype(np.float32),
        seconds=took,
    )


if __name__ == "__main__":
    dict(race=race, more=more, lane=lane)[sys.argv[1]](sys.argv[2])
