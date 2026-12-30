"""From the hum to the height of the waves: a straight line between two logarithms, tested on hidden pieces.

    pixi run dvc repro reports/gp-island-hum/dvc.yaml:waves

The year is cut into pieces of 225 hours, as long as buoy 46025 was silent in December. Each is hidden in turn, and the
line is fitted on the others; pieces with less than 48 readings are not scored. Writes `fits/waves.csv` (one row a
method), `fits/pieces.csv` (one row a piece), `fits/silent.csv` (the hours around the silence, with the buoys nearby) and
`fits/line.json` (the line on the whole year, and the scores in the silence).
"""

import json

import numpy as np
import pandas as pd
from model import HERE, hourly_median, read_hum, read_waves

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUOY, NEAR = CONFIG["buoy"], CONFIG["near"]
SILENT = tuple(pd.Timestamp(hour) for hour in CONFIG["silent"])
PIECE = CONFIG["piece"]  # hours
ENOUGH = CONFIG["enough"]  # hours with a reading, or a piece is not scored


def line(columns, target, use):
    """Least squares on the hours in `use`: the prediction everywhere, and the spread of what is left."""
    X = np.column_stack([np.ones(len(target)), *columns])
    weights = np.linalg.lstsq(X[use], target[use], rcond=None)[0]
    guess = X @ weights
    return guess, np.std((target - guess)[use]), weights


def across(target, out):
    """The logarithm on a straight line from the last reading before the piece to the first one after it."""
    left = target.copy()
    left[out] = np.nan
    return pd.Series(left).interpolate(limit_direction="both").to_numpy()


if __name__ == "__main__":
    waves = read_waves()
    height, near = (np.log(waves[name].to_numpy()) for name in (BUOY, NEAR))
    with np.load(HERE / "fits/year.npz") as saved:
        hum, bar = saved["mean"].astype(float), saved["sd"].astype(float)
    _, y, seen = read_hum()
    raw = hourly_median(y, seen)
    turn = 2 * np.pi * np.arange(len(hum)) / (24 * 365.25)
    ways = {
        "the hum": [hum],
        "hourly medians of the hum": [raw],
        "mean of the other pieces": [],
        "time of the year": [np.cos(turn), np.sin(turn)],
        "straight line across": None,
        "the buoy nearby": [near],
        "the buoy nearby and the hum": [near, hum],
    }
    ready = (
        np.isfinite(height) & np.isfinite(raw) & np.isfinite(near)
    )  # the same hours for every way
    piece = np.arange(len(hum)) // PIECE
    pieces, everything = [], {}
    for way, columns in ways.items():
        guess, spread = np.full(len(hum), np.nan), np.full(len(hum), np.nan)
        for k in np.unique(piece):
            out = piece == k
            if columns is None:
                guess[out] = across(height, out)[out]
            else:
                values, left, _ = line(columns, height, ready & ~out)
                guess[out], spread[out] = values[out], left
        everything[way] = guess, spread
        for k in np.unique(piece):
            use = (piece == k) & ready
            if use.sum() >= ENOUGH:
                miss = guess[use] - height[use]
                pieces.append(
                    dict(
                        way=way,
                        piece=k,
                        hours=use.sum(),
                        log_error=np.sqrt(np.mean(miss**2)),
                        inside=np.mean(np.abs(miss) < 2 * spread[use])
                        if columns is not None
                        else np.nan,
                    )
                )
    pieces = pd.DataFrame(pieces)
    rows = []
    for way, (guess, spread) in everything.items():
        mine = pieces[pieces.way == way]
        use = ready & np.isin(piece, mine.piece)
        miss = guess[use] - height[use]
        metres = np.exp(guess[use]) - np.exp(height[use])
        better = (
            mine.log_error.to_numpy()
            < pieces[pieces.way == "straight line across"].log_error.to_numpy()
        ).sum()
        rows.append(
            dict(
                way=way,
                pieces=len(mine),
                hours=use.sum(),
                log_error=np.sqrt(np.mean(miss**2)),
                metres=np.sqrt(np.mean(metres**2)),
                inside=np.nan
                if way == "straight line across"
                else np.mean(np.abs(miss) < 2 * spread[use]),
                better_than_line=better,
            )
        )
    rows = pd.DataFrame(rows)
    rows.to_csv(HERE / "fits/waves.csv", index=False, float_format="%.4g")
    pieces.to_csv(HERE / "fits/pieces.csv", index=False, float_format="%.4g")

    guess, spread, weights = line([hum], height, ready)
    around = (waves.index >= SILENT[0] - pd.Timedelta("4D")) & (
        waves.index <= SILENT[1] + pd.Timedelta("4D")
    )
    show = waves[around].copy()
    show["hum"], show["spread"], show["map_bar"] = (
        np.exp(guess[around]),
        spread,
        weights[1] * bar[around],
    )
    show["line"] = np.exp(across(height, np.isnan(height)))[around]
    show["near"] = np.exp(line([near], height, ready)[0])[around]
    show.to_csv(HERE / "fits/silent.csv", float_format="%.4g")
    inside = (show.index >= SILENT[0]) & (show.index <= SILENT[1])
    found = dict(slope=weights[1], spread=spread, map_bar=np.median(bar) * weights[1])
    for way in ("hum", "line"):
        found[f"{way}_in_the_silence"] = np.sqrt(
            np.nanmean(np.log(show[way] / show["near"])[inside] ** 2)
        )
    (HERE / "fits/line.json").write_text(
        json.dumps({name: float(value) for name, value in found.items()}, indent=1),
        encoding="utf-8",
    )
    print(rows.to_string(), found, sep="\n")
    print(show[inside][["hum", "near", "line"]].groupby(show[inside].index.day).max())
