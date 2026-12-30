"""Seconds and memory for all bottles with the fitted settings. A few minutes; the numbers depend on the machine.

    python reports/gp-ocean-oxygen/cost.py

Each part runs after the ones it needs, in one process, so the memory is the peak so far. Writes `fits/cost.json`.
"""

import json
import os
import resource
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import model
import numpy as np


def clock(out, name, run):
    begin = time.perf_counter()
    result = jax.block_until_ready(run())
    seconds, peak = (
        time.perf_counter() - begin,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    )
    out[name] = dict(seconds=round(seconds, 1), peak_gb=round(peak, 2))
    print(name, out[name], flush=True)
    return result


if __name__ == "__main__":
    fitted = json.loads((model.HERE / "fits/settings.json").read_text())
    theta, bottles = fitted["settings"], model.load()
    x, y = (
        bottles.x,
        bottles.oxygen - np.interp(bottles.depth, model.LEVELS, fitted["profile"]),
    )
    out = dict(bottles=len(y), count=model.NEIGHBOURS, cores=os.cpu_count())
    order = clock(out, "order", lambda: model.spread_out(theta, x))
    x, y = jnp.asarray(x[order]), jnp.asarray(y[order])
    near = clock(
        out,
        "neighbours",
        lambda: gl.vecchia_neighbors(
            model.kernel(theta), x, num_neighbors=model.NEIGHBOURS
        ),
    )
    slopes = jax.jit(
        jax.value_and_grad(lambda settings: model.score(settings, x, y, near))
    )
    clock(out, "compile", lambda: slopes(theta))
    clock(out, "slopes", lambda: slopes(theta))
    clock(out, "score", lambda: model.score(theta, x, y, near))
    (model.HERE / "fits/cost.json").write_text(json.dumps(out) + "\n")
