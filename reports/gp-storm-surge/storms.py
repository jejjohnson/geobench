"""The runs of the two simulators: storms from a Sobol sequence, and the highest level at the points of the coast."""

import time

import numpy as np
import surge
from scipy.stats import qmc
from surge import CONFIG as SURGE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KNOBS = ("place", "drop", "radius", "speed")
LEAST, MOST = np.array([CONFIG[k] for k in KNOBS]).T


def design(count, seed):
    """Storms spread evenly over the box of the four numbers, (count, 4)."""
    unit = qmc.Sobol(4, seed=seed).random_base2(int(np.ceil(np.log2(count))))[:count]
    return LEAST + unit * (MOST - LEAST)


def job(cell, storms):
    where = surge.coast_cells(surge.depths(cell), cell)
    start = time.perf_counter()
    levels = [surge.simulate(tuple(storm), cell)[0][where].tolist() for storm in storms]
    return dict(
        cell=cell, runs=len(levels), seconds=time.perf_counter() - start, levels=levels
    )


if __name__ == "__main__":
    fine, coarse = (SURGE["cells"][k] for k in ("fine", "coarse"))
    storms = {k: design(CONFIG["runs"][k], CONFIG["seeds"][k]) for k in CONFIG["runs"]}
    sets = {
        "fine": (fine, storms["fine"]),
        "test": (fine, storms["test"]),
        "coarse": (
            coarse,
            np.concatenate([storms["coarse"], storms["fine"], storms["test"]]),
        ),
    }
    tasks, names = [], []
    for name, (cell, rows) in sets.items():
        for part in np.array_split(
            rows, max(1, len(rows) // (8 if cell == fine else 200))
        ):
            tasks.append((cell, part.tolist()))
            names.append(name)
    done = run_jobs(job, tasks)
    levels = {
        k: np.concatenate(
            [d["levels"] for d, n in zip(done, names, strict=True) if n == k]
        )
        for k in sets
    }
    seconds = {
        c: sum(d["seconds"] for d in done if d["cell"] == c)
        / sum(d["runs"] for d in done if d["cell"] == c)
        for c in (fine, coarse)
    }
    x, y = surge.along(
        (np.arange(SURGE["points"]) + 0.5) * surge.coast_length() / SURGE["points"]
    )
    pool = len(storms["coarse"])
    split = pool + len(storms["fine"])
    np.savez_compressed(
        surge.HERE / "fits/storms.npz", x=x, y=y, seconds=[seconds[fine], seconds[coarse]], coarse=storms["coarse"], fine=storms["fine"], test=storms["test"],
        coarse_level=levels["coarse"][:pool], fine_level=levels["fine"], test_level=levels["test"],
        coarse_at_fine=levels["coarse"][pool:split], coarse_at_test=levels["coarse"][split:],
    )  # fmt: skip
    print({k: round(v, 2) for k, v in seconds.items()}, "seconds a run")
