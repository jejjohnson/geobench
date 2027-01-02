"""What the models of chapter 6 cost in seconds, each run after it has been compiled. Run it
when the machine does nothing else."""

import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from eddies import march
from fit_grid import CONFIG as GRID, constant, run as grid_run
from fit_models import CONFIG as MODELS, bell_map, grid_maps, particle_map, puff_maps
from grid import HERE, save
from make_eddies import BOX, CONFIG as RUN, air_of, begin, finer

import json

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def best(act):
    """The shortest of a few tries, after one that isn't counted."""
    act()
    took = []
    for _ in range(CONFIG["repeats"]):
        began = time.perf_counter()
        act()
        took.append(time.perf_counter() - began)
    return min(took)


if __name__ == "__main__":
    out = dict(cores=os.cpu_count(), grid={}, eddies={})
    k, box = constant(), GRID["box"]
    for name, (flat, upright) in GRID["runs"].items():
        cells = (box["east"] - box["west"]) / flat * box["side"] / flat * box["high"] / upright
        seconds = best(lambda: grid_run(flat, upright, GRID["blobs"]["one"], k, box["side"], GRID["seconds"]))
        out["grid"][name] = dict(cells=round(cells), seconds=seconds)
        print("grid", name, out["grid"][name], flush=True)
    for name, step in RUN["runs"].items():
        size = float(name)
        state = begin()
        if size < RUN["start"]["size"]:
            state = finer(state, round(RUN["start"]["size"] / size))
        shape = (CONFIG["gases"], *state[0].shape)
        gas, none = jnp.zeros(shape, "float32"), jnp.ones((shape[0], 1, *shape[2:]), "float32")
        held = lambda: jax.block_until_ready(march(air_of(size), (*state, gas), step, CONFIG["steps"], gas, none))
        each = best(held) / CONFIG["steps"]
        out["eddies"][name] = dict(cells=int(np.prod(shape[1:])), step=each, hour=each * 3600 / step)
        print("eddies", name, out["eddies"][name], flush=True)
    f = json.loads((HERE / "fits/models.json").read_text())
    sky, x, y = f["sky"], np.array(f["x"]), np.array(f["y"])
    edges = [np.append(v, v[-1] + MODELS["cell"]) - MODELS["cell"] / 2 for v in (x, y)]
    still = np.repeat([[sky["wind"], 0.0]], 90, 0)
    far = MODELS["band"][1] / sky["wind"]
    out["models"] = dict(
        plume=best(lambda: bell_map(sky, x, y)),
        puffs=best(lambda: puff_maps(sky, edges, still, [far // 60 * 60])),
        particles=best(lambda: particle_map(sky, edges, float(far))),
        grid=best(lambda: grid_maps(sky, far // 60 * 60)),
    )
    print(out["models"])
    save("times", out)
