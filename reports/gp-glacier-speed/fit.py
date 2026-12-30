"""Settings with the highest bound, from one reading of each group: writes `fits/settings.json`.

With all readings and the noise of a whole group on each of them, the readings scatter much less than their noise says,
and the bound would shrink the noise to make up for it. The exact GP on 3,000 of these readings is fitted as a check,
next to the bound on the same 3,000.
"""

import json

import numpy as np
from model import (
    HERE,
    START,
    exact,
    grid,
    in_window,
    load,
    one_in_ten,
    one_of_each_group,
    solve,
    split,
    summarise,
    windows,
)
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


GRIDS = CONFIG["grids"]  # km and days between two places of Z
FEW = CONFIG["few"]


def best(data, score, start):
    loss = lambda logs: -score(np.exp(logs)) / len(data.y)
    found = minimize(
        loss,
        np.log(start),
        method="L-BFGS-B",
        bounds=[(v - 3, v + 3) for v in np.log(START)],
        options=dict(maxiter=60, ftol=1e-7),
    )
    return np.exp(found.x), -found.fun * len(data.y)


if __name__ == "__main__":
    everything, _ = load()
    data = one_of_each_group(everything)
    settings, rows = START, []
    for every in GRIDS:
        Z = grid(*every)
        settings, bound = best(
            data, lambda v, Z=Z: solve(summarise(v, Z, data))[2], settings
        )
        rows.append(
            dict(
                every=every,
                M=len(Z[0]) * len(Z[1]),
                settings=settings.tolist(),
                bound=float(bound),
            )
        )
        print(rows[-1], flush=True)
    few = data.take(
        np.sort(
            np.random.default_rng(CONFIG["seed"]).choice(
                len(data.y), FEW, replace=False
            )
        )
    )
    by_exact, score = best(
        few, lambda v: exact(v, few, few.x[:1], few.t[:1])[0], settings
    )
    by_bound, bound = best(few, lambda v: solve(summarise(v, Z, few))[2], settings)
    check = dict(
        N=FEW,
        settings=by_exact.tolist(),
        score=float(score),
        by_bound=by_bound.tolist(),
        bound=float(bound),
    )
    print(check)
    # what the bound says if it sees every reading of a group, with the noise of the whole group on each of them
    Z = grid(*GRIDS[0])
    all_readings, _ = best(
        everything, lambda v: solve(summarise(v, Z, everything))[2], START
    )
    # and without any reading that `hide.py` hides later
    touched = [in_window(*span) for span in windows()] + [one_in_ten]
    seen = one_of_each_group(
        split(lambda t, pair: np.any([hide(t, pair) for hide in touched], axis=0))[0]
    )
    without = START
    for every in GRIDS:
        Z = grid(*every)
        without, _ = best(seen, lambda v, Z=Z: solve(summarise(v, Z, seen))[2], without)
    print(all_readings, len(seen.y), without)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(
        json.dumps(
            dict(
                N=len(data.y),
                settings=settings.tolist(),
                by_grid=rows,
                exact=check,
                all_readings=all_readings.tolist(),
                without_hidden=without.tolist(),
            ),
            indent=1,
        )
    )
