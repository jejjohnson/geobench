"""One posterior mean for each pixel, with settings that are shared: a loop, a compiled loop, a batch, and one factor for each pattern of clouds."""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from model import CONFIG as MODEL
from model import HERE, LEVEL, NOISE, kernel, looks, pack, predict

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def middle(theta, day, y, there, at):
    return predict(theta, day, y, there, at)[0]


if __name__ == "__main__":
    day, index = looks()
    seen, count, few = pack(day, index), len(index), CONFIG["loop"]
    theta = jnp.log(
        jnp.array(json.loads((HERE / "fits/fields.json").read_text())["shared"])
    )
    timed = lambda call, **more: median_seconds(
        lambda: jax.block_until_ready(call()), at_least=CONFIG["seconds"], **more
    )
    one = jax.jit(middle)
    rows = [tuple(jnp.asarray(a[p]) for a in seen) for p in range(few)]
    at = jnp.asarray(day)
    seconds = dict(
        loop=timed(lambda: [middle(theta, *r, at) for r in rows], fewest=1)
        / few
        * count,
        compiled=timed(lambda: [one(theta, *r, at) for r in rows]) / few * count,
    )

    size = MODEL["batch"]
    batch = jax.jit(jax.vmap(middle, (None, 0, 0, 0, None)))
    cuts = lambda n: [
        tuple(jnp.asarray(a[i : min(i + size, n)]) for a in seen)
        for i in range(0, n, size)
    ]
    scaling = []
    for n in CONFIG["counts"]:
        parts = cuts(n)
        scaling.append(
            dict(
                pixels=n,
                seconds=timed(
                    lambda parts=parts: [batch(theta, *p, at) for p in parts]
                ),
            )
        )
    seconds["batch"] = scaling[-1]["seconds"]

    # pixels under the same clouds share the matrix: one factor for each pattern, and then products only
    clear = np.isfinite(index)
    patterns, which = np.unique(clear, axis=0, return_inverse=True)
    K = np.asarray(kernel(at, at, theta))

    def by_pattern():
        out = np.empty((count, len(day)))
        order = np.argsort(which, kind="stable")
        for pattern, pixels in zip(
            patterns, np.split(order, np.cumsum(np.bincount(which))[:-1]), strict=True
        ):
            A = K[np.ix_(pattern, pattern)] + NOISE**2 * np.eye(pattern.sum())
            out[pixels] = (
                LEVEL
                + (
                    K[:, pattern]
                    @ np.linalg.solve(A, (index[np.ix_(pixels, pattern)] - LEVEL).T)
                ).T
            )
        return out

    seconds["patterns"] = timed(by_pattern)
    ways = np.concatenate([np.asarray(batch(theta, *p, at)) for p in cuts(count)])
    worst = float(np.abs(ways - by_pattern()).max())
    said = dict(
        cores=os.cpu_count(),
        pixels=count,
        patterns=len(patterns),
        seconds=seconds,
        scaling=scaling,
        difference=worst,
    )
    (HERE / "fits/speed.json").write_text(json.dumps(said))
    print(said)
