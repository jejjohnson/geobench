"""A year without ships: all 4,772 readings of 2016, predicted from the 19 other years.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:quiet

Here a GP of one year has nothing to work with. The rivals are the trend and one yearly cycle per box of 5 degrees.
The three cruises that cross the turn of the year are left out as a whole. The settings are fitted again on the same
kind of lists as in `fit.py`, without 2016, so nothing here has seen that year.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import DRAWS, PART, YEARS, fit
from hide import RANK, TOLERANCE, box_cycles, compare
from model import HERE, SEED, Settings, around, ships, solve_all, times_kernel, trend

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


YEAR_AWAY = CONFIG["year_away"]


def lists(seen, y):
    """Draws of whole cruises and single years, as in `fit.py`, from the readings that are left."""
    ids = np.random.default_rng(SEED).permutation(np.unique(seen.cruise))
    rows = [np.isin(seen.cruise, ids[k::PART]) for k in range(DRAWS)] + [
        seen.year == year for year in YEARS if year != YEAR_AWAY
    ]
    return [(seen.pick(r).where, y[r]) for r in rows]


if __name__ == "__main__":
    sea = ships()
    new = sea.pick(sea.year == YEAR_AWAY)
    seen = sea.pick(~np.isin(sea.cruise, new.cruise))
    line = trend(seen)
    y = around(seen, line)
    start = Settings(
        **json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    )
    with ProcessPoolExecutor(3) as pool:
        found = fit(lists(seen, y), pool, start)
    s = Settings(**found["settings"])
    table = pd.DataFrame(dict(cruise=new.cruise, truth=around(new, line), trend=0.0))
    for harmonics in (1, 2):
        table[f"box_{harmonics}"] = box_cycles(seen, y, new, harmonics)
    v, left = solve_all(seen.where, y, s, RANK, TOLERANCE)
    table["all"] = times_kernel(new.where, seen.where, s, v)[:, 0]
    said = dict(
        settings=found,
        cruises=len(set(new.cruise)),
        readings=len(new.co2),
        steps=len(left) - 1,
        rows=compare(
            table, ["trend", "box_1", "box_2", "all"], np.random.default_rng(SEED)
        ),
    )
    (HERE / "fits/quiet.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    print(json.dumps(said, indent=1, default=float))
