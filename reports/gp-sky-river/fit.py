"""The settings, from exact fits on random readings: the mean of eight draws of 2,500. Four at a time, one BLAS thread each."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import HERE, SEED, Settings, fit_exact, read_week

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, READINGS = CONFIG["draws"], CONFIG["readings"]


def one(draw):
    week = read_week()
    rows = np.random.default_rng([SEED, draw]).choice(
        len(week.vapour), READINGS, replace=False
    )
    return fit_exact(week.where[rows], week.vapour[rows] - week.vapour.mean())[0]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        found = np.array(list(pool.map(one, range(DRAWS))))
    out = dict(
        settings=Settings(*found.mean(0).tolist())._asdict(),
        spread=Settings(*found.std(0, ddof=1).tolist())._asdict(),
        draws=found.tolist(),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1))
    print(out)
