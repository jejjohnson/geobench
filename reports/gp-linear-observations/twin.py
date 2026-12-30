"""A sea that we made ourselves, to see whether the averages pay when their assumption holds.

    pixi run dvc repro reports/gp-linear-observations/dvc.yaml:twin

A sea is drawn from the model, seen by the 826 pixels of 21 March as averages, and scored at 1,200 of the
places where the infrared saw the real one. The pixels get one of two errors of the same total size: a new one
for each pixel, or one that neighbours share, with the size and the width that we measured. The infrared
never enters. Written to `fits/twin.csv`.
"""

import os

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


os.environ["OPENBLAS_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from fit import SHOWN, measured_errors
from model import BEAM, HERE, NEAR_PIXEL, Day, Sea, apart, tables


CONFIG = read_settings(__file__)


SIZE, WIDTHS, MEAN = CONFIG["size"], CONFIG["widths"], CONFIG["mean"]
SEEDS, PLACES, WAVES = range(CONFIG["seeds"]), CONFIG["places"], CONFIG["waves"]


def draw_sea(rng, wide, points, pixels):
    """One sea at `points`, and its averages over `pixels`.

    A Matérn sea is a sum of waves whose wavenumbers follow a Student-t. The average over a round Gaussian
    footprint only makes each wave smaller, by exp(−b²κ²/2), so no rule for the integral is needed.
    """
    kappa = (
        rng.standard_normal((WAVES, 2))
        / wide
        / np.sqrt(rng.chisquare(5, WAVES) / 5)[:, None]
    )
    phase, left = (
        rng.uniform(0, 2 * np.pi, WAVES),
        np.exp(-(BEAM**2) * (kappa**2).sum(1) / 2),
    )
    high = SIZE * np.sqrt(2 / WAVES)
    return MEAN + high * np.cos(points @ kappa.T + phase).sum(1), MEAN + high * np.cos(
        pixels @ kappa.T + phase
    ) @ left


def one(job):
    wide, seed = job
    rng = np.random.default_rng(seed)
    day = Day(tables(), SHOWN)
    near = np.flatnonzero(day.to_pixel < NEAR_PIXEL)
    at = day.s[rng.choice(near, PLACES, replace=False)]
    n = len(day.x)
    sea, pixels = draw_sea(rng, wide, at, day.x)
    size, shared_wide, noise, _ = measured = measured_errors(SHOWN)
    total = np.hypot(size, noise)
    lumps = np.linalg.cholesky(
        size**2 * matern(apart(day.x, day.x), shared_wide) + noise**2 * np.eye(n)
    )
    z = rng.standard_normal(n)
    rows = []
    for error, wrong in (("own", total * z), ("shared", lumps @ z)):
        for name in ("points", "averages", "averages_shared"):
            fitted = Sea(day.x, pixels + wrong, day.edge, name, measured).fit()
            mean, sd = fitted.predict(at)
            off = mean - sea
            rows.append(
                dict(
                    true_width=wide,
                    seed=seed,
                    error=error,
                    model=name,
                    width_km=fitted.settings[1],
                    size=fitted.settings[0],
                    rms=np.sqrt(np.mean(off**2)),
                    inside=np.mean(np.abs(off) < 2 * sd),
                )
            )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [row for part in pool.map(one, product(WIDTHS, SEEDS)) for row in part]
    table = pd.DataFrame(rows)
    table.round(4).to_csv(HERE / "fits/twin.csv", index=False)
    print(
        table.groupby(["true_width", "error", "model"])[
            ["width_km", "size", "rms", "inside"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
