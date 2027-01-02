"""The eddies of tutorial 6.4: twelve compressor stations on the afternoon of 6.3, each with a
leak that stops after half an hour, and the wind that a mast at each of them would write down.

Writes `fits/station.npz`: the gas from above [look, station, y, x] in kg/m² for 1 kg/s, and
the wind at the masts [look, (u, v), station] in m/s.
"""

import jax.numpy as jnp
import numpy as np
from grid import HERE
from make_eddies import CONFIG as RUN, air_of, run

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)

if __name__ == "__main__":
    size = float(CONFIG["cube"])
    air, step = air_of(size), RUN["runs"][CONFIG["cube"]]
    with np.load(HERE / f"fits/moment_{CONFIG['cube']}.npz") as file:
        d = dict(file)
    state = [jnp.asarray(d[k], "float32") for k in "uvw"] + [jnp.asarray(d["t"].astype("float32") + 300)]
    high, n = d["u"].shape[:2]
    a, b = CONFIG["places"]
    spots = [(round((j + 0.5) * n / b), round((i + 0.5) * n / a)) for j in range(b) for i in range(a)]
    sources, keep = np.zeros((len(spots), high, n, n), "float32"), np.ones((len(spots), 1, n, n), "float32")
    near, far = (round(m / size) for m in RUN["gas"]["taken"])
    for s, (row, column) in enumerate(spots):
        sources[s, 0, row, column] = 1 / size**3
        keep[s, :, :, np.arange(column - far, column - near) % n] = 0
    gas = jnp.zeros(sources.shape, "float32")
    turn = lambda f, s: np.roll(f, (n // 2 - spots[s][0], far - spots[s][1]), (-2, -1))
    rows, columns = np.array(spots).T
    # from the middle of the lowest cubes down to the mast, by the logarithm
    down = np.log(CONFIG["mast"] / air.roughness) / np.log(size / 2 / air.roughness)
    column, winds = [], []
    for look in range(round(CONFIG["last"] / CONFIG["every"])):
        on = look * CONFIG["every"] < CONFIG["leak"]
        state, gas, _, fast = run(air, state, gas, step, CONFIG["every"], jnp.asarray(sources * on), jnp.asarray(keep))
        u, v = (np.asarray(f[0]) for f in state[:2])
        mid = (u[rows, columns] + u[rows, columns - 1]) / 2, (v[rows, columns] + v[rows - 1, columns]) / 2
        winds.append(np.array(mid) * down)
        column.append([turn(c.sum(0) * size, s) for s, c in enumerate(np.asarray(gas))])
        if look % 10 == 9:
            print(look + 1, "fastest", round(fast, 1), "m/s", flush=True)
    np.savez_compressed(HERE / "fits/station.npz", column=np.array(column, "float32"), wind=np.array(winds, "float32"), at=np.array([n // 2, far]))
