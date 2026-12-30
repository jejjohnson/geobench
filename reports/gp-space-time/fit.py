"""Fit the settings to all seven satellites and read the maps.

Writes `fits/settings.json`, `fits/cost.json`, `fits/maps.npz` (the mean and the standard deviation at every node and
step), `fits/offsets.csv` (one a pass) and `fits/memory.csv` (the best score at a row of fixed memories).
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from model import HERE, NX, NY, Solved, Tracks, fit, readings, write
from scipy.linalg import cholesky

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


MEMORIES = CONFIG["memories"]  # days


def dense_factor(n):
    """Seconds to factor a dense covariance of `n` readings, without the time to fill it."""
    t = np.linspace(0, 1, n)
    K = np.exp(-np.abs(t[:, None] - t))
    K[np.diag_indices(n)] += 0.1
    begin = time.perf_counter()
    cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    return time.perf_counter() - begin


def at_memory(job):
    memory, start = job
    settings, found = fit(Tracks(readings()), fixed={"memory": memory}, start=start)
    return dict(score=-found.fun, ended=found.message, **settings)


if __name__ == "__main__":
    table = readings()
    tracks = Tracks(table)
    settings, found = fit(tracks)
    begin = time.perf_counter()
    for _ in range(3):
        solved = Solved(settings, tracks)
    once = (time.perf_counter() - begin) / 3
    begin = time.perf_counter()
    maps, sd = solved.mean, np.sqrt([np.diag(block) for block in solved.cov[0]])
    after = time.perf_counter() - begin
    left = table["y"] - solved.sea(table["x"], table["z"], table["day"])[0]
    print(
        found.message,
        found.nfev,
        "scores,",
        round(once, 2),
        "s a score,",
        round(after, 2),
        "s for the maps",
    )

    write(
        "settings.json",
        dict(
            settings=settings,
            score=solved.score,
            rho=float(solved.rho),
            left_rms=float(np.sqrt((left**2).mean())),
            mean_anomaly_cm=float(table["height_cm"].mean()),
            smallest=float(table["height_cm"].min()),
            largest=float(table["height_cm"].max()),
            spread=float(table["height_cm"].std()),
        ),
    )
    # in a file of its own, or the other stages would run again whenever the clock differs
    write(
        "cost.json",
        dict(
            scores=found.nfev,
            seconds_score=once,
            seconds_maps=after,
            seconds_dense_factor=dense_factor(len(table)),
        ),
    )
    shape = (len(maps), NX, NY)
    np.savez_compressed(
        HERE / "fits/maps.npz",
        mean=maps.reshape(shape).astype(np.float32),
        sd=sd.reshape(shape).astype(np.float32),
    )
    solved.offsets().rename("offset_cm").to_csv(
        HERE / "fits/offsets.csv", index_label="number", float_format="%.4f"
    )
    with ProcessPoolExecutor(4) as pool:
        row = pd.DataFrame(
            pool.map(at_memory, [(memory, settings) for memory in MEMORIES])
        )
    row.to_csv(HERE / "fits/memory.csv", index=False, float_format="%.6g")
    print(row.round(2).to_string())
