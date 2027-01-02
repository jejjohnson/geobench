"""The runs of tutorial 6.3: the same warm afternoon on cubes of 100, 50 and 25 m, each with
four burst pipelines in it that don't know of each other.

`python make_eddies.py <cube>` writes `fits/eddies_<cube>.npz` (the pictures, and means over
each level) and `fits/moment_<cube>.npz` (the last moment whole). The finest takes about
an hour on four cores.
"""

import math
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from eddies import Air, march, mixing

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
BOX, GAS = CONFIG["box"], CONFIG["gas"]


def air_of(size):
    return Air(size=size, **CONFIG["air"])


def begin():
    """Still layers, and a little noise below the lid."""
    rule, lid = CONFIG["start"], CONFIG["lid"]
    size = rule["size"]
    n, high = round(BOX["wide"] / size), round(BOX["high"] / size)
    z = (np.arange(high) + 0.5) * size
    warm = CONFIG["air"]["warm"] + np.where(z > lid["height"], lid["jump"] + lid["above"] * (z - lid["height"]), 0)
    noise = np.random.default_rng(rule["seed"]).normal(size=(high, n, n)) * rule["kick"]
    t = warm[:, None, None] + noise * (z < lid["height"])[:, None, None]
    still = np.zeros_like(t)
    return [jnp.asarray(f, "float32") for f in (still + CONFIG["air"]["wind"], still, still, t)]


def finer(state, times):
    """Every cube cut into `times`³, straight lines between the old middles."""
    out = []
    for f in state:
        f = np.asarray(f, float)
        for axis in (1, 2):
            n = f.shape[axis]
            at = (np.arange(n * times) + 0.5) / times - 0.5
            low = np.floor(at).astype(int)
            part = (at - low).reshape([-1 if a == axis else 1 for a in range(3)])
            f = np.take(f, low % n, axis) * (1 - part) + np.take(f, (low + 1) % n, axis) * part
        at = np.clip((np.arange(len(f) * times) + 0.5) / times - 0.5, 0, len(f) - 1)
        low = np.minimum(np.floor(at).astype(int), len(f) - 2)
        part = (at - low)[:, None, None]
        out.append(jnp.asarray(f[low] * (1 - part) + f[low + 1] * part, "float32"))
    return out


def run(air, state, gas, step, seconds, sources, keep):
    n = math.ceil(seconds / step)  # a step as long as asked, or a bit shorter, so that the time comes out
    out, (star, fast) = march(air, (*state, gas), seconds / n, n, sources, keep)
    fast = float(fast.max())
    if not np.isfinite(fast):
        raise SystemExit("the run blew up")
    return out[:4], out[4], float(star.mean()), fast


def levels(air, state):
    """Means over each level: the winds, the warmth, and what the swirls do there."""
    u, v, w, t = (np.asarray(f, float) for f in state)
    z = (np.arange(len(u)) + 0.5) * air.size
    k = np.asarray(mixing(air, *state, z[:, None, None].astype("float32")), float)
    off = lambda f: f - f.mean((1, 2), keepdims=True)
    top = lambda f: np.concatenate([(f[1:] + f[:-1]) / 2, f[-1:]])  # at the tops, as w is
    slope = np.concatenate([np.diff(t, axis=0) / air.size, np.zeros_like(t[:1])])
    power = np.abs(np.fft.rfft(off(w), axis=2)) ** 2
    power[:, :, 1:] *= 2
    return dict(
        u=u.mean((1, 2)), v=v.mean((1, 2)), t=t.mean((1, 2)),
        uu=(off(u) ** 2).mean((1, 2)), vv=(off(v) ** 2).mean((1, 2)), ww=(w**2).mean((1, 2)),
        www=(w**3).mean((1, 2)), wt=(w * off(top(t))).mean((1, 2)),
        small=(-top(k) / air.prandtl * slope).mean((1, 2)), k=k.mean((1, 2)),
        waves=power.mean(1) / u.shape[2] ** 2,
    )


if __name__ == "__main__":
    name = sys.argv[1]
    size, step = float(name), CONFIG["runs"][name]
    first, air = CONFIG["start"], air_of(float(name))
    n, high = round(BOX["wide"] / size), round(BOX["high"] / size)
    none = jnp.zeros((0, 1, 1, 1), "float32")
    warm = air_of(first["size"])
    state = begin()
    state, _, star, fast = run(warm, state, none, first["step"], first["seconds"], none, none)
    if size < first["size"]:
        state = finer(state, round(first["size"] / size))
    started = time.time()
    state, _, star, fast = run(air, state, none, step, CONFIG["settle"], none, none)
    print("settled: u*", round(star, 3), "fastest", round(fast, 1), "m/s", round(time.time() - started), "s", flush=True)

    rate = GAS["rate"] / 3600  # kg/s
    places = [(round(y * n), round(x * n)) for x, y in GAS["sources"]]
    sources = np.zeros((len(places), high, n, n), "float32")
    keep = np.ones((len(places), 1, n, n), "float32")
    near, far = (round(m / size) for m in GAS["taken"])
    for s, (row, column) in enumerate(places):
        sources[s, 0, row, column] = rate / size**3
        keep[s, :, :, np.arange(column - far, column - near) % n] = 0
    sources, keep = jnp.asarray(sources), jnp.asarray(keep)
    gas = jnp.zeros((len(places), high, n, n), "float32")

    # every gas is turned so that its source is in the same cell
    middle, back = n // 2, far
    turn = lambda f, s: np.roll(f, (middle - places[s][0], back - places[s][1]), (-2, -1))
    column, ground, wall, rows = [], [], [], []
    looks = round((GAS["fill"] + GAS["last"]) / GAS["every"])
    for look in range(looks):
        state, gas, star, fast = run(air, state, gas, step, GAS["every"], sources, keep)
        if (look + 1) * GAS["every"] <= GAS["fill"]:
            continue
        held = np.asarray(gas, float)
        column.append([turn(c.sum(0) * size, s) for s, c in enumerate(held)])
        ground.append([turn(c[0], s) for s, c in enumerate(held)])
        wall.append([turn(c.sum(1, keepdims=True) * size, s)[:, 0] for s, c in enumerate(held)])
        rows.append(levels(air, state) | dict(star=star))
        if look % 10 == 9:
            print(look + 1, "of", looks, "u*", round(star, 3), "fastest", round(fast, 1), "m/s;", round(time.time() - started), "s", flush=True)
    (HERE / "fits").mkdir(exist_ok=True)
    u, v, w, t = (np.asarray(f) for f in state)
    # the last moment whole: m/s, K off 300, and each gas as a share of its strongest cell
    gas, much = np.asarray(gas), np.asarray(gas).max((1, 2, 3), keepdims=True)
    half = dict(u=u, v=v, w=w, t=t - 300, gas=gas / much)
    np.savez_compressed(
        HERE / f"fits/moment_{name}.npz", much=much[:, 0, 0, 0], places=places,
        **{k: f.astype("float16") for k, f in half.items()},
    )
    np.savez_compressed(
        HERE / f"fits/eddies_{name}.npz",
        # kg/m2, kg/m3 and kg/m2 of gas: in each picture, and the source's row and column
        column=np.array(column, "float32"), ground=np.array(ground, "float32"),
        wall=np.array(wall, "float32"), at=np.array([middle, back]),
        **{k: np.array([r[k] for r in rows], "float32") for k in rows[0]},
        # one moment of the air: along the wind, and from above
        side=np.stack([w[:, 0], t[:, 0]]).astype("float32"),
        plan=np.stack([w[round(h / size) - 1] for h in (100, 300, 600)]).astype("float32"),
        last=gas[0, :, places[0][0]].astype("float32"),
    )
