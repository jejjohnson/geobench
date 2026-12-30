"""Other choices of parts and maps, each fitted on its own: `fits/alternatives.csv`. For the first two,
`fits/leak.npz` holds what the trend and the season of the whole sea are in the mean of each year.

- `ours`: a trend, a season without its yearly mean, and weather of two widths
- `season_keeps_mean`: the season's kernel as it is usually written, which can hold a trend too
- `one_width`: weather of one width
- `with_line`: a straight line that the whole sea shares, on top of ours; its warming is that of the line alone
- `spells`: a fourth part for spells of a few years, with the trend held at a memory of 30 years
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import ends
from model import HERE, OFF, Solved, distances, fit, readings, whole_sea


CHOICES = {
    "ours": OFF,
    "season_keeps_mean": OFF | {"season_mean": 1.0},
    "one_width": OFF | {"narrow": 0.0, "narrow_km": 150.0},
    "with_line": OFF,
    "spells": {"season_mean": 0.0, "trend_years": 30.0},
}


def one(name):
    boxes, t, y = readings()
    Y, lag, distance = y - y.mean(axis=0), np.abs(t[:, None] - t), distances(boxes)
    settings, found = fit(
        lag,
        distance,
        Y,
        fixed=CHOICES[name],
        line=t - t.mean() if name == "with_line" else None,
    )
    solved = Solved(
        settings, lag, distance, Y, t - t.mean() if name == "with_line" else None
    )
    if name == "with_line":
        warm, sd = (
            solved.slope * (ends(len(t)) @ t),
            solved.slope_sd * (ends(len(t)) @ t),
        )
    else:
        warm, sd = (
            float(v[0, 0])
            for v in solved.warming(ends(len(t))[None], whole_sea(boxes)[None])
        )
    yearly = np.kron(np.eye(len(t) // 12), np.ones(12) / 12)
    leak = (
        {
            f"{name}_{part}": np.stack(
                solved.warming(yearly, whole_sea(boxes)[None], K)
            )[..., 0]
            for part, K in (("trend", solved.K_trend), ("season", solved.K_season))
        }
        if name in ("ours", "season_keeps_mean")
        else {}
    )
    return leak, dict(
        model=name,
        score=solved.score,
        warming=warm,
        warming_sd=sd,
        ended=found.message,
        **settings,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, CHOICES))
    table = pd.DataFrame([row for _, row in found])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/leak.npz",
        **{key: values for leak, _ in found for key, values in leak.items()},
    )
    table.to_csv(HERE / "fits/alternatives.csv", index=False, float_format="%.5g")
    print(table.T.to_string())
