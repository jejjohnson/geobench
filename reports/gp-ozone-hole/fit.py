"""The three settings, from the exact GP on 4,000 random readings at a time.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:fit

4,000 readings on this map are 140 km apart, so most of them don't share their small detail, and the assumption of
independent errors is much closer to the truth than for all pixels. Eight draws show how much the settings depend on
the readings.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import GUESS, HERE, SEED, Settings, exact, read_day
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, SIZE = CONFIG["draws"], CONFIG["size"]


def fit(seed):
    day = read_day()
    rows = np.random.default_rng([SEED, seed]).choice(
        len(day.ozone), SIZE, replace=False
    )
    x, y = day.where[rows], day.ozone[rows] - day.ozone.mean()
    best = minimize(
        lambda p: -exact(x, y, Settings(*np.exp(p))),
        np.log(GUESS),
        method="Nelder-Mead",
        options=dict(xatol=2e-3, fatol=0.05, maxiter=150),
    )
    found = Settings(*np.exp(best.x))
    return dict(
        **found._asdict(),
        score=-best.fun,
        score_of_guess=exact(x, y, GUESS),
        converged=bool(best.success),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        draws = list(pool.map(fit, range(DRAWS)))
    logs = np.log([[draw[name] for name in Settings._fields] for draw in draws])
    settings = Settings(*np.exp(logs.mean(0)))
    said = dict(
        settings=settings._asdict(),
        spread=dict(zip(Settings._fields, np.exp(logs).std(0, ddof=1), strict=True)),
        draws=draws,
    )
    (HERE / "fits/settings.json").write_text(json.dumps(said, indent=1) + "\n")
    print(json.dumps(said, indent=1))
