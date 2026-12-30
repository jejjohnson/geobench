"""Hide stretches of good days of the buoy and predict them, with settings that never saw those years.

    pixi run dvc repro reports/gp-markov-chain/dvc.yaml:hide

The test is every year of the buoy from 1998 to 2023 but 2012 and 2013, cut into stretches of 5 to 180 days
that have a reading on the day before and on the day after. One stretch is hidden at a time. The season, and
the offset and the noise of the satellite (from the shared days of the year before and the year after), are
measured again without it. The size and the memory of the anomaly come from the page's two years, or from the
half of the record (up to 2010, or after) that the stretch is not in.

Writes `fits/hidden.csv` (one row per stretch and method) and `fits/scores.csv` (their summary).
"""

import numpy as np
import pandas as pd
from model import (
    HALVES,
    HERE,
    NOISE_FLOOR_C,
    PAGE,
    anomalies,
    posterior,
    readings,
    usual,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = list(CONFIG["lengths"])
AROUND = CONFIG[
    "around"
]  # days on each side that the chain sees; its memory is some weeks
SPLIT = pd.Timestamp(HALVES["late"].start)
DRAWS, SEED = (
    CONFIG["draws"],
    CONFIG["seed"],
)  # of the stretches, for the error bars of the scores


def stretches(buoy, length):
    """The first days of the stretches of `length` days, side by side, that lie inside a full record."""
    full = buoy.notna().to_numpy().copy()
    full[buoy.index.get_indexer(buoy[PAGE].index)] = False
    first, t = [], 1
    while t + length < len(full):
        within_one_half = (buoy.index[t] < SPLIT) == (
            buoy.index[t + length - 1] < SPLIT
        )
        if within_one_half and full[t - 1 : t + length + 1].all():
            first.append(t)
            t += length
        else:
            t += 1
    return first


def predict(table, first, length, seas):
    """What each method says about the hidden days: {method: (guess, error bar)}, as anomalies, and the truth.

    `seas` holds the size and the memory of the anomaly, by the name of the record they come from.
    """
    last = first + length
    left = table.copy()
    left.iloc[first:last, 0] = np.nan
    season = usual(left["buoy"])
    near = slice(max(0, first - AROUND), last + AROUND)
    left, season, truth = left.iloc[near], season.iloc[near], table["buoy"].iloc[near]
    apart = (left["satellite"] - left["buoy"]).dropna()
    offset, noise = apart.mean(), apart.std()
    y = anomalies(left, season, offset)
    here = np.arange(first, last) - near.start
    truth = (truth - season).to_numpy()[here]
    edge = y[0, [here[0] - 1, here[-1] + 1]]
    said = {
        "season": (np.zeros(length), None),
        "line": (np.interp(here, [here[0] - 1, here[-1] + 1], edge), None),
    }
    for sea, (size, memory) in seas.items():
        theta = np.log([size, memory, NOISE_FLOOR_C, noise])
        for name, drop in [("buoy", 1), ("satellite", 0), ("both", None)]:
            part = y.copy()
            if drop is not None:
                part[drop] = np.nan
            mean, variance, _, _ = posterior(part, theta)
            said[f"{name}, {sea}"] = (
                mean[here],
                np.sqrt(variance[here] + NOISE_FLOOR_C**2),
            )
    return (
        said,
        truth,
        dict(
            offset=offset,
            noise=noise,
            shared=len(apart),
            nights=int(np.isfinite(y[1, here]).sum()),
        ),
    )


if __name__ == "__main__":
    table = readings()
    settings = pd.read_csv(HERE / "fits/settings.csv").pivot(
        index="fitted_to", columns="setting", values="value"
    )
    sea = settings[["size_c", "memory_days"]]
    rows = []
    for length in LENGTHS:
        for first in stretches(table["buoy"], length):
            early = table.index[first] < SPLIT
            seas = {
                "two years": sea.loc["both"],
                "long record": sea.loc["late" if early else "early"],
            }
            said, truth, about = predict(table, first, length, seas)
            for name, (guess, sd) in said.items():
                off = guess - truth
                inside = np.nan if sd is None else np.sum(np.abs(off) <= 2 * sd)
                rows.append(
                    [
                        length,
                        table.index[first].date(),
                        name,
                        np.sum(off**2),
                        inside,
                        *about.values(),
                    ]
                )
    hidden = pd.DataFrame(
        rows, columns=["days", "first", "method", "squares", "inside", *about]
    )
    hidden.round(5).to_csv(HERE / "fits/hidden.csv", index=False)

    rng, scores = np.random.default_rng(SEED), []
    for length, part in hidden.groupby("days"):
        squares = part.pivot(index="first", columns="method", values="squares")
        inside = part.pivot(index="first", columns="method", values="inside")
        picks = rng.integers(len(squares), size=(DRAWS, len(squares)))
        for name in squares:
            draws = np.sqrt(squares[name].to_numpy()[picks].mean(1) / length)
            against = [
                draws - np.sqrt(squares[other].to_numpy()[picks].mean(1) / length)
                for other in ("line", "buoy, long record")
            ]
            scores.append(
                [
                    length,
                    name,
                    len(squares),
                    np.sqrt(squares[name].mean() / length),
                    *np.quantile(draws, [0.025, 0.975]),
                    *np.quantile(against, [0.025, 0.975], axis=1).T.ravel(),
                    inside[name].sum(min_count=1) / length / len(squares),
                ]
            )
    scores = pd.DataFrame(
        scores,
        columns=[
            "days",
            "method",
            "stretches",
            "error_c",
            "low",
            "high",
            "line_low",
            "line_high",
            "buoy_low",
            "buoy_high",
            "inside",
        ],
    )
    scores.to_csv(HERE / "fits/scores.csv", index=False, float_format="%.6f")
    print(scores[scores["method"].str.contains("long|line|season")].to_string())
    nights = (
        hidden[hidden["method"] == "both, long record"]
        .groupby("days")[["nights", "offset", "noise", "shared"]]
        .agg(["mean", "min", "max"])
    )
    print(nights)
