"""One pass over all 59 million readings: the best summary for the settings and places that the batches found.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:whole

This is the bound of tutorial 10.1, which needs every reading once for each settings that it tries. Here it says how far
the summary from a few hundred thousand readings is from the best one, and what one pass costs.
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from model import HERE, Sea, Summary, bound, load, predict, sums, write_json

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BLOCK = CONFIG["block"]


@jax.jit
def add(state, theta, places, x, y, weight):
    b, B = sums(theta, places, x, y, weight)
    return Summary(state.b + b, state.B + B)


if __name__ == "__main__":
    sea = Sea()
    level = json.loads((HERE / "fits/fit.json").read_text())["level"]
    theta, places, small = load("grouped")
    noise = jnp.exp(theta[3]) ** 2
    each = np.repeat(
        1 / sea.count, sea.count
    )  # the weight of a reading in its group, in the order of `sea.order`
    rows = np.arange(len(sea.order))
    state, start = Summary.empty(len(places)), None
    for i in range(0, len(rows), BLOCK):
        part = rows[i : i + BLOCK]
        x, y = sea.at(sea.order[part])
        pad = BLOCK - len(part)  # one shape for every block
        x, y, w = (
            np.pad(x, ((0, pad), (0, 0))),
            np.pad(y - level, (0, pad)),
            np.pad(each[part], (0, pad)),
        )
        state = jax.block_until_ready(
            add(
                state,
                theta,
                places,
                jnp.asarray(x),
                jnp.asarray(y),
                jnp.asarray(w) / noise,
            )
        )
        if start is None:
            start = time.perf_counter()  # without the compilation
        if i % (100 * BLOCK) == 0:
            print(i, time.perf_counter() - start, flush=True)
    seconds = (time.perf_counter() - start) * len(rows) / (len(rows) - BLOCK)

    said = dict(seconds=seconds, readings=len(rows), groups=sea.groups)
    # the bound of both summaries over the groups, from two million random readings
    rng = np.random.default_rng(CONFIG["seed"])
    draws = [sea.batch(rng, 20_000, True) for _ in range(100)]
    for name, summary in (("batches", small), ("whole", state)):
        said[name] = float(
            np.mean(
                [
                    bound(
                        theta,
                        places,
                        summary.guide(),
                        jnp.asarray(x),
                        jnp.asarray(y - level),
                        sea.groups,
                    )
                    for x, y in draws
                ]
            )
        )
    new = jnp.asarray(draws[0][0])
    (a, va), (b, vb) = (predict(theta, places, s, new) for s in (small, state))
    said["map"] = dict(
        apart=float(jnp.sqrt(((a - b) ** 2).mean())),
        bar=float(jnp.sqrt(vb).mean()),
        bar_batches=float(jnp.sqrt(va).mean()),
    )
    np.savez_compressed(HERE / "fits/whole.npz", b=state.b, B=np.asarray(state.B))
    write_json("whole", said)
    print(said)
