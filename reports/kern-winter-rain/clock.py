"""Seconds for the same ridge regression in both spaces. Writes `fits/clock.json`.

    pixi run dvc repro reports/kern-winter-rain/dvc.yaml:clock

Wide: the 76 maps, with more and more of their cells. Tall: six columns of random numbers, with more and more rows.
The numbers belong to the machine that ran it (4 cores), the median of three runs, or one run if it takes more than a second.
"""

import json
from time import perf_counter

import numpy as np
from model import HERE, dual, primal, winters

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CELLS, ROWS, COLUMNS = CONFIG["cells"], CONFIG["rows"], 6


def seconds(run):
    times = []
    while len(times) < 3 and sum(times) < 1:
        start = perf_counter()
        run()
        times.append(perf_counter() - start)
    return float(np.median(times))


def both(X, y):
    X, y = X - X.mean(0), y - y.mean()
    a, b = primal(X, y, 1.0), X.T @ dual(X @ X.T, y, 1.0)  # also wakes up the threads
    assert np.allclose(a, b, atol=1e-8 * abs(b).max())
    return seconds(lambda: primal(X, y, 1.0)), seconds(
        lambda: X.T @ dual(X @ X.T, y, 1.0)
    )


if __name__ == "__main__":
    X, rain, *_ = winters()
    past, rng = np.isfinite(rain), np.random.default_rng(CONFIG["seed"])
    X, y = X[past][:, rng.permutation(X.shape[1])], rain[past]
    wide = [both(X[:, :d], y) for d in CELLS]
    tall = [both(rng.normal(size=(n, COLUMNS)), rng.normal(size=n)) for n in ROWS]
    out = dict(cells=CELLS, wide=wide, rows=ROWS, tall=tall, columns=COLUMNS)
    (HERE / "fits/clock.json").write_text(json.dumps(out) + "\n")
    print(np.array(wide), np.array(tall))
