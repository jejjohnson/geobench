"""Two tests against the usual way. Writes `fits/made_up.csv`, `fits/hidden.csv` and `fits/hidden.npz`.

1. Fields with a known truth. Each wave has the same variance everywhere inside its box of Wheeler and Kiladis, so
   the shapes are the boxes' and not ours. The rest has the smoothed power of the real record with random phases: for
   each wave the smaller one of its power to the east and to the west, since the real waves go one way.
2. The future, from 200 days between 2010 and 2024. The usual year and the settings come from 1987 to 2009, and a
   forecast sees only the days before. What we predict is the mean over five days and 30° of longitude, and single
   readings as well.
"""

import datetime as dt
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import OTHERS
from model import (
    FIRST,
    HERE,
    NOISE,
    START,
    WAVES,
    Ahead,
    anomalies,
    boxes,
    fit,
    gather,
    grid,
    in_box,
    read,
    readings,
)
from scipy.ndimage import uniform_filter

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SEED, FIELDS, SIZE = (
    CONFIG["seed"],
    range(*CONFIG["fields"]),
    CONFIG["size"],
)  # fields 0 to 3 were used to decide that the MJO only goes east
SPLIT = (dt.date(*CONFIG["split"]) - FIRST).days
PAST, LEADS, AHEAD = CONFIG["past"], CONFIG["leads"], CONFIG["ahead"]
STAND = (dt.date(*CONFIG["stand"]) - FIRST).days  # the forecast of the figure


def made_up(seed, power):
    """A field, and the waves in it."""
    rng = np.random.default_rng([SEED, seed])
    m, w = grid(*power.shape)
    draw = lambda table: (
        np.fft.ifft2(np.sqrt(table) * np.fft.fft2(rng.normal(size=table.shape))).real
    )  # noqa: E731
    mirror = lambda x: np.roll(x[::-1, ::-1], (1, 1), axis=(0, 1))  # noqa: E731
    even = lambda x: 0.5 * (x + mirror(x))  # noqa: E731
    tables = {k: even(in_box(k, m, w).astype(float)) for k in WAVES}
    truth = {k: draw(SIZE**2 * v / v.mean()) for k, v in tables.items()}
    smooth = uniform_filter(power, (101, 3), mode="wrap")
    return draw(np.minimum(smooth, np.roll(smooth[:, ::-1], 1, axis=1))) + sum(
        truth.values()
    ), truth


def one_field(seed):
    Y, truth = made_up(
        seed, np.abs(np.fft.fft2(anomalies(readings()), norm="ortho")) ** 2
    )
    settings, found = fit(gather(Y))
    means, bars, _ = read(settings, Y)
    usual, rows = boxes(Y), []
    for k in WAVES:
        off = means[k] - truth[k]
        rows.append(
            dict(
                field=seed,
                wave=k,
                truth=truth[k].std(),
                gp=np.sqrt(np.mean(off**2)),
                boxes=np.sqrt(np.mean((usual[k] - truth[k]) ** 2)),
                bar=bars[k],
                inside=100 * np.mean(np.abs(off) < 2 * bars[k]),
                converged=found.success,
            )
        )
    return rows


def boxes_ahead(Y, long=4096):
    """The usual way in real time: the mean of the last 120 days stays, and zeros stand in for the days to come."""
    level = Y[-120:].mean(axis=0)
    padded = np.vstack([Y[-(long - 1024) :] - level, np.zeros((1024, Y.shape[1]))])
    return level + sum(boxes(padded).values())[long - 1024 :][:AHEAD]


def wide(x):
    """Means over five days (rows) and 30° of longitude."""
    return uniform_filter(uniform_filter1(x), (1, 10), mode="wrap")


def uniform_filter1(x):
    return np.stack([x[max(0, n - 2) : n + 3].mean(axis=0) for n in range(len(x))])


def past_and_ahead(train, name):
    settings, _ = fit(gather(train), START if name == "sum" else OTHERS[name])
    parts = (*WAVES, "slow", "red") if name == "sum" else ("product",)
    return settings, Ahead(settings, PAST, AHEAD, parts)


if __name__ == "__main__":
    folder = HERE / "fits"
    Y = anomalies(readings(), seen=SPLIT)
    days = np.linspace(SPLIT, len(Y) - AHEAD, 200).astype(int)
    with ProcessPoolExecutor(4) as pool:
        models = pool.map(past_and_ahead, [Y[:SPLIT]] * 2, ["sum", "one product"])
        fields = pool.map(one_field, FIELDS)
        (settings, ahead), (single, ahead_single) = models
        table = pd.DataFrame([row for rows in fields for row in rows])
    table.to_csv(folder / "made_up.csv", index=False, float_format="%.4f")
    print(table.drop(columns="field").groupby("wave").agg(["mean", "std"]).to_string())

    came = np.stack([Y[n : n + AHEAD] for n in days])
    said = {
        "usual year": np.zeros_like(came),
        "boxes": np.stack([boxes_ahead(Y[:n]) for n in days]),
        "one product": np.stack([ahead_single(Y[:n]) for n in days]),
        "sum": np.stack([ahead(Y[:n]) for n in days]),
    }
    rows = []
    miss = {
        name: np.stack(
            [
                np.mean((wide(a) - wide(b)) ** 2, axis=1)
                for a, b in zip(guess, came, strict=True)
            ]
        )
        for name, guess in said.items()
    }
    for name, guess in said.items():
        for lead in LEADS:
            row = dict(model=name, lead=lead)
            for kind, turn in (("wide", wide), ("reading", lambda x: x)):
                a, b = (np.stack([turn(x)[lead - 1] for x in z]) for z in (guess, came))
                each = np.mean((a - b) ** 2, axis=1)
                row |= {
                    f"{kind}_error": np.sqrt(each.mean()),
                    f"{kind}_match": np.sum(a * b)
                    / np.sqrt(np.sum(a**2) * np.sum(b**2))
                    if a.any()
                    else np.nan,
                }
            if (
                name != "sum"
            ):  # how much more it misses than the sum, over the standard error of 200 pairs
                more = (miss[name] - miss["sum"])[:, lead - 1]
                row |= dict(
                    behind=more.mean() / (more.std(ddof=1) / np.sqrt(len(more)))
                )
            if name in ("sum", "one product"):
                model, s = (
                    (ahead, settings) if name == "sum" else (ahead_single, single)
                )
                bar = np.sqrt(model.sd[lead - 1] ** 2 + s[NOISE] ** 2)
                row |= dict(
                    bar=bar,
                    inside=100
                    * np.mean(np.abs(guess[:, lead - 1] - came[:, lead - 1]) < 2 * bar),
                )
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "hidden.csv", index=False, float_format="%.4f")
    print(table.to_string(), {k: round(v, 3) for k, v in settings.items()}, sep="\n")
    np.savez_compressed(
        folder / "hidden.npz",
        came=Y[STAND - 60 : STAND + AHEAD].astype(np.float32),
        said=ahead(Y[:STAND]).astype(np.float32),
    )
