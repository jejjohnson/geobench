"""More numbers of tutorial 6.2: what swirls inside a box, cut out of the finest large-eddy
run, and how much of it Smagorinsky's recipe brings back.

The run goes on from its last moment. At each of a few moments its cubes are put together
to larger boxes: what crosses a wall, less what the mean wind in the wall carries, is what
a recipe has to make up for.
"""

import jax.numpy as jnp
import numpy as np
from grid import HERE, save
from make_eddies import CONFIG as RUN, GAS, air_of, run
from eddies import mixing
from plumax.les_fvm import make_grid, smagorinsky_k_h
from plumax.les_fvm.wind import PrescribedWindField

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def boxed(f, b, c):
    """Means over boxes of c cubes in height and b × b on the ground."""
    nz, ny, nx = f.shape
    return f.reshape(nz // c, c, ny // b, b, nx // b, b).mean((1, 3, 5))


def through(f, b, c, axis):
    """Means over the wall ahead of each box, from values on the faces ahead of each cube."""
    if axis == 2:
        f = f[:, :, b - 1 :: b]
        return f.reshape(len(f) // c, c, f.shape[1] // b, b, -1).mean((1, 3))
    f = f[:, b - 1 :: b]
    return f.reshape(len(f) // c, c, f.shape[1], f.shape[2] // b, b).mean((1, 4))


def uphill():
    """The warmth at each height over the whole run, and the heat that goes up there."""
    with np.load(HERE / f"fits/eddies_{CONFIG['cube']}.npz") as file:
        warm, heat = file["t"].astype(float).mean(0), (file["wt"] + file["small"]).astype(float).mean(0)
    size = float(CONFIG["cube"])
    return dict(middle=(np.arange(len(warm)) + 0.5) * size, warm=warm, top=(np.arange(len(heat)) + 1) * size, heat=heat)


def hidden(air, state, gas, side):
    """For each gas: the sums behind the K that is needed, and behind Smagorinsky's."""
    d, high = air.size, CONFIG["high"]
    b, c = round(side / d), round(high / d)
    u, v, w, t = (np.asarray(f, float) for f in state)
    z = (np.arange(len(u)) + 0.5)[:, None, None].astype("float32") * d
    own = np.asarray(mixing(air, *state, z), float) / air.prandtl  # what the cubes don't see themselves
    wide = [through(u, b, c, 2), through(v, b, c, 1)]
    nz, ny, nx = wide[0].shape
    grid = make_grid((0.0, side * nx, nx), (0.0, side * ny, ny), (0.0, high * nz, nz))
    on_boxes = PrescribedWindField(grid, lambda _: (*(jnp.asarray(f, "float32") for f in wide), jnp.zeros((nz, ny, nx))))
    smag = np.asarray(smagorinsky_k_h(on_boxes, grid, t=0.0), float)
    under, rows = slice(0, round(CONFIG["below"] / high)), []
    for g in np.asarray(gas, float):
        held, flux, step, says = boxed(g, b, c), [], [], []
        for axis, wind, mean in ((2, u, wide[0]), (1, v, wide[1])):
            ahead = np.roll(g, -1, axis)
            face = (g + ahead) / 2
            small = (own + np.roll(own, -1, axis)) / 2 * (ahead - g) / d
            lost = through(wind * face - small, b, c, axis) - mean * through(face, b, c, axis)
            slope = (np.roll(held, -1, axis) - held) / side
            flux.append(lost[under].ravel())
            step.append(-slope[under].ravel())
            says.append((-(smag + np.roll(smag, -1, axis)) / 2 * slope)[under].ravel())
        f, s, m = map(np.concatenate, (flux, step, says))
        rows.append([f @ s, s @ s, m @ s, f @ f, m @ m, f @ m])
    return rows


if __name__ == "__main__":
    size = float(CONFIG["cube"])
    air, step = air_of(size), RUN["runs"][CONFIG["cube"]]
    with np.load(HERE / f"fits/moment_{CONFIG['cube']}.npz") as file:
        d = dict(file)
    state = [jnp.asarray(d[k], "float32") for k in "uvw"] + [jnp.asarray(d["t"].astype("float32") + 300)]
    gas = jnp.asarray(d["gas"], "float32")
    places, n = d["places"], gas.shape[-1]
    sources, keep = np.zeros(gas.shape, "float32"), np.ones((len(gas), 1, n, n), "float32")
    near, far = (round(m / size) for m in GAS["taken"])
    for s, (row, column) in enumerate(places):
        sources[s, 0, row, column] = GAS["rate"] / 3600 / size**3 / d["much"][s]
        keep[s, :, :, np.arange(column - far, column - near) % n] = 0
    sums = []
    for _ in range(CONFIG["moments"]):
        state, gas, _, fast = run(air, state, gas, step, CONFIG["apart"], jnp.asarray(sources), jnp.asarray(keep))
        sums.append([hidden(air, state, gas, side) for side in CONFIG["boxes"]])
        print("fastest", round(fast, 1), "m/s", flush=True)
    a = np.array(sums)  # [moment, box, gas, sum]
    need, says = a[..., 0] / a[..., 1], a[..., 2] / a[..., 1]
    # how well the recipe knows, wall by wall, which way and how much
    alike = a[..., 5] / np.sqrt(a[..., 3] * a[..., 4])
    whole = a.sum((0, 2))
    out = dict(boxes=CONFIG["boxes"], need=need, says=says, alike=alike, need_all=whole[:, 0] / whole[:, 1], says_all=whole[:, 2] / whole[:, 1], uphill=uphill())
    save("boxes", out)
    for i, side in enumerate(CONFIG["boxes"]):
        q = np.quantile(need[:, i], [0.1, 0.5, 0.9]).round(1)
        print(side, "m: needed", q, "all", out["need_all"][i].round(1), "Smagorinsky", out["says_all"][i].round(1), "alike", np.median(alike[:, i]).round(2))
