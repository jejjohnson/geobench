"""Seconds for the 20 nearest neighbours of N points, with all distances in batches and with a tree. Writes `fits/clock.json`.

    pixi run dvc repro reports/kern-many-points/dvc.yaml:clock

The numbers belong to the machine that ran it (4 cores), the median of three runs.
"""

import json
from time import perf_counter

import numpy as np
from points import HERE, in_batches, neighbours, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NS, K, RUNS = CONFIG["ns"], CONFIG["k"], CONFIG["runs"]


def seconds(run):
    times = []
    for _ in range(RUNS):
        start = perf_counter()
        run()
        times.append(perf_counter() - start)
    return float(np.median(times))


if __name__ == "__main__":
    _, X, _, _, _ = readings()
    X, out = (
        X[np.random.default_rng(CONFIG["seed"]).permutation(len(X))],
        dict(n=NS, k=K, batches=[], tree=[]),
    )
    neighbours(X, X, K)  # wake up the threads
    for n in NS:
        some = X[:n]
        assert np.allclose(
            np.take_along_axis(
                ((some[:50, None] - some[None]) ** 2).sum(-1),
                in_batches(some, some[:50], K),
                1,
            )
            ** 0.5,
            neighbours(some, some[:50], K)[0],
            atol=1e-3,
        )
        out["batches"].append(seconds(lambda some=some: in_batches(some, some, K)))
        out["tree"].append(seconds(lambda some=some: neighbours(some, some, K)))
        print(n, out["batches"][-1], out["tree"][-1])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/clock.json").write_text(json.dumps(out))
