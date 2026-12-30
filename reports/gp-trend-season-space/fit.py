"""Fit the sum to all 43 years and read its parts.

Writes `fits/settings.json`, `fits/cost.json`, `fits/parts.npz` (every part at every month and box), `fits/warming.csv` (the last
ten years minus the first ten, in every box, from the sum of GPs and from straight lines) and `fits/draws.npz`.
"""

import json
import time

import numpy as np
import pandas as pd
from model import HERE, Solved, distances, fit, readings, usual, whole_sea

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


# boxes to look at closely: the middle of a one-degree box, east and north
PLACES = CONFIG["places"]
SEED = CONFIG["seed"]


def ends(months, years=10):
    """The mean of the last `years` minus that of the first."""
    over = np.zeros(months)
    over[: 12 * years], over[-12 * years :] = -1 / (12 * years), 1 / (12 * years)
    return over


if __name__ == "__main__":
    boxes, t, y = readings()
    Y, lag, distance = y - y.mean(axis=0), np.abs(t[:, None] - t), distances(boxes)
    begin = time.perf_counter()
    settings, found = fit(lag, distance, Y)
    took = time.perf_counter() - begin
    solved = Solved(settings, lag, distance, Y)
    begin = time.perf_counter()
    for _ in range(5):
        Solved(settings, lag, distance, Y).gradient()
    once = (time.perf_counter() - begin) / 5
    print(found.message, found.nfev, round(took), "s,", round(once, 2), "s a score")

    means = solved.means()
    left = Y - sum(means.values())
    sd = {
        name: np.sqrt(solved.variance(K, np.diag(K), name != "weather"))
        for name, K in (
            ("trend", solved.K_trend),
            ("season", solved.K_season),
            ("weather", solved.K_fast),
        )
    }
    where = np.vstack([np.eye(len(boxes)), whole_sea(boxes)])
    warm, warm_sd = solved.warming(ends(len(t))[None], where)
    _, _, slope, slope_sd = usual(t, Y @ where.T, t)
    years = ends(len(t)) @ t

    folder = HERE / "fits"
    folder.mkdir(exist_ok=True)
    table = pd.concat(
        [boxes[["lon", "lat"]], pd.DataFrame(dict(lon=["whole sea"], lat=[""]))],
        ignore_index=True,
    )
    table.assign(
        gp=warm[0], gp_sd=warm_sd[0], line=slope * years, line_sd=slope_sd * years
    ).to_csv(folder / "warming.csv", index=False, float_format="%.4f")
    np.savez_compressed(
        folder / "parts.npz",
        **{k: v.astype(np.float32) for k, v in means.items()},
        **{f"{k}_sd": v.astype(np.float32) for k, v in sd.items()},
    )
    index = [
        int(np.flatnonzero((boxes["lon"] == lon) & (boxes["lat"] == lat))[0])
        for lon, lat in PLACES.values()
    ]
    versions = solved.draws(np.random.default_rng(SEED), 5, index)
    np.savez_compressed(
        folder / "draws.npz",
        places=np.array(index),
        **{k: v.astype(np.float32) for k, v in versions.items()},
    )
    report = dict(
        settings=settings, score=solved.score, left_rms=float(np.sqrt(np.mean(left**2)))
    )
    # in a file of its own, or the other stages would run again whenever the clock differs
    (folder / "cost.json").write_text(
        json.dumps(
            dict(seconds_fit=took, scores=found.nfev, seconds_score=once), indent=1
        )
        + "\n"
    )
    (folder / "settings.json").write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps(report, indent=1),
        table.tail(1),
        warm[0, :-1].min(),
        warm[0, :-1].max(),
    )
