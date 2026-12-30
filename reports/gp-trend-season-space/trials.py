"""Two trials against the usual way: the mean of each calendar month, then a straight line in every box.

- `fits/hidden.csv`, `fits/hidden.npz`: fitted on 1982 to 2020, predicted for the 48 months of 2021 to 2024. Once more with a
  straight line that the whole sea shares, which we added after the sum without it had lost this trial.
- `fits/made_up.csv`: twelve seas with a trend that we know. The trend of each box is its real warming, but
  bent (it starts slowly), the season is the real one and grows by a tenth, and the weather is what the usual
  way leaves over in the real sea, with its years shuffled. None of the three is a draw from our kernels.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import ends
from model import HERE, Solved, distances, fit, readings, usual, whole_sea

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HIDDEN = CONFIG["hidden"]
SEAS = CONFIG["seas"]


def inside(error, sd):
    return float(100 * np.mean(np.abs(error) < 2 * sd))


def hidden_end():
    boxes, t, y = readings()
    old, new = slice(None, -HIDDEN), slice(-HIDDEN, None)
    mean = y[old].mean(axis=0)
    lag, distance = np.abs(t[:, None] - t), distances(boxes)
    settings, _ = fit(lag[old, old], distance, y[old] - mean)
    solved = Solved(settings, lag[old, old], distance, y[old] - mean)
    guess, sd = solved.forecast(lag[new, old])
    middle = t[old].mean()
    settings, _ = fit(lag[old, old], distance, y[old] - mean, line=t[old] - middle)
    both = Solved(settings, lag[old, old], distance, y[old] - mean, t[old] - middle)
    more, more_sd = both.forecast(lag[new, old], t[new] - middle)
    scores = {"gp": solved.score, "gp with a line": both.score}
    line, line_sd, _, _ = usual(t[old], y[old], t[new])
    season = y[old].reshape(-1, 12, y.shape[1]).mean(axis=0)[np.arange(HIDDEN) % 12]
    rows = []
    for name, g, s in (
        ("gp", guess + mean, sd),
        ("gp with a line", more + mean, more_sd),
        ("usual", line, line_sd),
        ("season only", season, None),
    ):
        error = y[new] - g
        rows += [
            dict(
                way=name,
                year=2021 + k,
                rms=np.sqrt(np.mean(error[12 * k : 12 * k + 12] ** 2)),
                bias=error[12 * k : 12 * k + 12].mean(),
            )
            for k in range(HIDDEN // 12)
        ]
        rows += [
            dict(
                way=name,
                year="all",
                rms=np.sqrt(np.mean(error**2)),
                bias=error.mean(),
                inside=None if s is None else inside(error, s),
                sd=None if s is None else s.mean(),
                score=scores.get(name),
                slope=both.slope if "line" in name else None,
                slope_sd=both.slope_sd if "line" in name else None,
            )
        ]
    np.savez_compressed(
        HERE / "fits/hidden.npz",
        gp=(guess + mean).astype(np.float32),
        gp_sd=sd.astype(np.float32),
        more=(more + mean).astype(np.float32),
        more_sd=more_sd.astype(np.float32),
        line=line.astype(np.float32),
        line_sd=line_sd.astype(np.float32),
    )
    return pd.DataFrame(rows)


def made_up(seed):
    rng = np.random.default_rng(seed)
    boxes, t, y = readings()
    lag, distance = np.abs(t[:, None] - t), distances(boxes)
    fitted, _, slope, _ = usual(t, y, t)
    u = (t - t[0]) / (t[-1] - t[0])
    bent = 42 * (0.4 * u + 0.6 * u**2)
    season = y.reshape(-1, 12, y.shape[1]).mean(axis=0) - y.mean(axis=0)
    weather = (
        (y - fitted)
        .reshape(-1, 12, y.shape[1])[rng.permutation(len(t) // 12)]
        .reshape(y.shape)
    )
    sea = (
        np.outer(bent, slope)
        + np.tile(season, (len(t) // 12, 1)) * (0.95 + 0.1 * u[:, None])
        + weather
    )
    sea -= sea.mean(axis=0)
    over = ends(len(t))
    truth = (over @ bent) * slope
    where = np.vstack([np.eye(len(boxes)), whole_sea(boxes)])
    truth = where @ truth
    settings, found = fit(lag, distance, sea)
    warm, sd = Solved(settings, lag, distance, sea).warming(over[None], where)
    _, _, line, line_sd = usual(t, sea @ where.T, t)
    rows = []
    for name, g, s in (
        ("gp", warm[0], sd[0]),
        ("usual", line * (over @ t), line_sd * (over @ t)),
    ):
        error = g - truth
        rows.append(
            dict(
                sea=seed,
                way=name,
                rms=np.sqrt(np.mean(error[:-1] ** 2)),
                inside=inside(error[:-1], s[:-1]),
                sd=s[:-1].mean(),
                whole_error=error[-1],
                whole_sd=s[-1],
                truth=truth[-1],
                steps=found.nfev if name == "gp" else 0,
            )
        )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        end = pool.submit(hidden_end)
        seas = pd.DataFrame(
            [row for rows in pool.map(made_up, range(SEAS)) for row in rows]
        )
        end = end.result()
    end.to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.4f")
    seas.to_csv(HERE / "fits/made_up.csv", index=False, float_format="%.4f")
    print(
        end.to_string(),
        seas.to_string(),
        seas.groupby("way").mean().to_string(),
        sep="\n",
    )
