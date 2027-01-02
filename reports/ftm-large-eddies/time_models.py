"""What the models of chapter 6 cost in seconds, each run after it has been compiled. Run it
when the machine does nothing else."""

import json
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
from eddies import march
from fit_emulator import CONFIG as LEARN, models
from fit_grid import CONFIG as GRID, constant, radius_of, run as grid_run
from fit_models import CONFIG as MODELS, bell_map, grid_maps, particle_map, puff_maps
from grid import HERE, save
from make_eddies import BOX, CONFIG as RUN, air_of, begin, finer
from transport import M, N, boxes, copy, fine_minute, on_boxes, swirls, truth

from geobench.core.timing import best_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def best(act):
    """The shortest of a few tries, after one that isn't counted."""
    act()
    return best_seconds(act, CONFIG["repeats"])


def copies():
    """Half an hour of gas and one footprint by the fine model of 6.5 and its copies. The
    fine model also with its steps run again on the way back instead of kept (checkpoints)."""
    rule = LEARN["test"]
    u, v = swirls(np.random.default_rng(rule["seed"]), rule["steps"])
    q, eye = jnp.zeros((M, M)).at[M // 2, 3].set(1e-5), jnp.zeros((M, M)).at[M // 2, M // 2].set(1.0)
    fine, flat, rows = (jnp.asarray(u), jnp.asarray(v)), on_boxes(jnp.asarray(u), jnp.asarray(v)), {}
    again = jax.checkpoint(lambda c, u, v, q: fine_minute(c, u, v, q))
    last = lambda minute, size: lambda w, q: jax.lax.scan(lambda c, x: (minute(c, *x, q), None), jnp.zeros((size, size)), w)[0]
    runs = dict(teacher=(lambda w, q: truth(*w, q)[-1], fine), checkpoints=(lambda w, q: boxes(last(again, N)(w, q)), fine))
    runs |= {name: (lambda w, q, step=step: copy(step, w, q)[-1], flat) for name, step in models(LEARN["rival"][1]).items()}
    for name, (run, w) in runs.items():
        ahead = jax.jit(run)
        back = jax.jit(lambda w, q, run=run: jax.vjp(lambda q: run(w, q), q)[1](eye)[0]).lower(w, q).compile()
        rows[name] = dict(
            run=best(lambda ahead=ahead, w=w: jax.block_until_ready(ahead(w, q))),
            back=best(lambda back=back, w=w: jax.block_until_ready(back(w, q))),
            held=back.memory_analysis().temp_size_in_bytes,
        )
    return rows


if __name__ == "__main__":
    out = dict(cores=os.cpu_count(), grid={}, eddies={})
    k, box = constant(), GRID["box"]
    for name, (flat, upright) in GRID["runs"].items():
        cells = (box["east"] - box["west"]) / flat * box["side"] / flat * box["high"] / upright
        seconds = best(lambda: grid_run(flat, upright, radius_of("one", flat, upright), k, box["side"], GRID["seconds"]))
        out["grid"][name] = dict(cells=round(cells), seconds=seconds)
        print("grid", name, out["grid"][name], flush=True)
    for name, step in RUN["runs"].items():
        size = float(name)
        step = RUN["gas"]["every"] / math.ceil(RUN["gas"]["every"] / step)  # as the run takes it between two pictures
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
    out["copies"] = copies()
    print(out["copies"])
    save("times", out)
