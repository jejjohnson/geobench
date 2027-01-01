"""Writes `fits/plumes.npz`: the chain of puffs that fits each of the 400 simulated plumes
of chapter 19 best, straight and with bends."""

import jax.numpy as jnp
import numpy as np
from balance import Ground, Plumes, leaks, readings
from inversion import BENT, HERE, STRAIGHT, best_fit, cells, first_guess, fit, reader_of

from geobench.tutorials.runs import run_jobs


PARTS = 8


def part(number):
    """Every eighth plume: the best z of each chain, the error of
    the plume itself and the covariance of z."""
    ground = Ground()
    plumes, reader = Plumes(ground.unit), reader_of(ground)
    out = {n: {k: [] for k in ("z", "own", "bars")} for n in ("straight", "bent")}
    for i, (_, reading) in enumerate(readings(plumes, ground, leaks())):
        if i % PARTS != number:
            continue
        z, picture = first_guess(reading, ground), jnp.array(cells(reading))
        straight = best_fit(reader, picture, z, STRAIGHT)
        bent = fit(reader, picture, straight[0], BENT)
        for n, found in (("straight", straight), ("bent", bent)):
            for k, v in zip(("z", "own", "bars"), found, strict=False):
                out[n][k].append(np.array(v))
    return dict(number=number, of=out)


if __name__ == "__main__":
    made = run_jobs(part, [(k,) for k in range(PARTS)])
    values = {}
    for n in ("straight", "bent"):
        for k in ("z", "own", "bars"):
            parts = [np.array(m["of"][n][k]) for m in made]
            whole = np.empty((sum(map(len, parts)), *parts[0].shape[1:]))
            for number, some in enumerate(parts):
                whole[number::PARTS] = some
            values[f"{n}_{k}"] = whole
    np.savez_compressed(HERE / "fits/plumes.npz", **values)
