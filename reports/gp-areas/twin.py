"""When does the map help? The satellite's shares as a world that we know, and days that really are coin flips.

    pixi run dvc repro reports/gp-areas/dvc.yaml:twin

Each world draws hot days from the satellite's share of each sea, for as many days as the buoys leave when we
keep every tenth. `there` leaves the buoys where they were, `anywhere` deals the same numbers of days to the
seas at random, and `plenty` gives each sea that `anywhere` picked a reading on every tenth day of the year.
Writes `fits/twin.csv`, a row per world and model, for the seas with and without a day.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import APART, guess, score
from model import HERE, SEED, counts, truth

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WORLDS = CONFIG["worlds"]


def one(job):
    where, world = job
    rng, share, days = np.random.default_rng([SEED, world]), truth(), counts(APART)[0]
    n = {
        "there": days,
        "anywhere": (dealt := rng.permutation(days)),
        "plenty": np.where(dealt > 0, days.max(), 0),
    }[where]
    y = rng.binomial(n, share).astype(float)
    return [
        dict(
            where=where,
            world=world,
            model=name,
            group=group,
            **score(guess(name, n, y), share, here),
        )
        for name in ("none", "map", "both")
        for group, here in (("no day", n == 0), ("some days", n > 0))
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [
            row
            for found in pool.map(
                one,
                [
                    (where, k)
                    for where in ("there", "anywhere", "plenty")
                    for k in range(WORLDS)
                ],
            )
            for row in found
        ]
    (HERE / "fits").mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(HERE / "fits/twin.csv", index=False)
