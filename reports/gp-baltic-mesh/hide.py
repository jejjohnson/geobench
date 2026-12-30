"""Hide casts and predict them: all of them inside circles of 50 km, and in single cells of 8 km.

    pixi run dvc repro reports/gp-baltic-mesh/dvc.yaml:hide

The centres are cells with a cast, chosen one after the other as far as possible from all before, until no cell is more than 100 km
from one. The circles are dealt into five parts. For each part every model is fitted again without these casts, noise per
region included, and predicts the mean of the casts in each hidden cell of 8 km. The second test does the same with a fifth of
all cells at a time, dealt at random, so that most hidden cells keep a neighbour.

Writes `fits/hidden.csv` (circles) and `fits/single.csv` (cells), a row per cell and model, and `fits/hidden.json`: per model and part of the sea the root mean
square error and the share inside two error bars, and 95 % ranges of differences from whole circles (or cells) drawn again.
"""

from concurrent.futures import ProcessPoolExecutor

import fit
import model
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RADIUS, APART, PARTS, NEAREST, DRAWS, SEED = (
    CONFIG["radius"],
    CONFIG["apart"],
    CONFIG["parts"],
    CONFIG["nearest"],
    CONFIG["draws"],
    CONFIG["seed"],
)
START = CONFIG["start"]  # km, the first centre: east of Gotland
SEAS = ("straits", "gulfs", "open")
WHOLE = (
    "nearest",
    *(name for name in fit.MODELS if name != "water_6"),
)  # not the slowest
SINGLE = (
    "nearest",
    "straight",
    "water",
    "evened",
    "water_12",
)  # the models of the second test
PAIRS = (("straight", "water"), ("evened", "water"), ("one_noise", "water"), ("water_12", "water"), ("months", "water_12"),
         ("straight_months", "months"), ("months", "nearest"), ("straight_months", "nearest"))  # fmt: skip


def centres(middle):
    chosen = [int(np.argmin(np.linalg.norm(middle - START, axis=1)))]
    away = np.linalg.norm(middle - middle[chosen[0]], axis=1)
    while away.max() > APART:
        chosen.append(int(away.argmax()))
        away = np.minimum(away, np.linalg.norm(middle - middle[chosen[-1]], axis=1))
    return middle[chosen]


def part_of_the_sea(at):
    """The Kattegat and the Danish straits; the gulfs of Finland and Riga; everything else."""
    x, y = at.T
    finland, riga = (
        (x > 150) & (y > -60) & (y < 220),
        (x > 140) & (y > -300) & (y < -80),
    )
    return np.where(x < -395, "straits", np.where(finland | riga, "gulfs", "open"))


def plan(kind, part):
    """The casts, their cells, which casts are hidden, and the group of each cell: its circle, or itself."""
    places, salt, day = model.casts()
    grid, rng = model.cells(places), np.random.default_rng(SEED)
    if kind == "cells":
        group = np.arange(len(grid.count))
        hidden = (rng.permutation(len(group)) % PARTS)[grid.of] == part
    else:
        circles = centres(grid.middle)
        away = np.linalg.norm(places[:, None] - circles, axis=2)
        away[:, rng.permutation(len(circles)) % PARTS != part] = np.inf
        hidden = away.min(1) < RADIUS
        group = np.zeros(len(grid.count), int)
        group[grid.of[hidden]] = away.argmin(1)[hidden]
    return places, salt, day, grid, hidden, group


def one(job):
    kind, name, part = job
    places, salt, day, grid, hidden, group = plan(kind, part)
    cell = np.unique(grid.of[hidden])
    # a cell on the border of a circle counts with its hidden casts only
    mean = lambda values: np.bincount(
        grid.of[hidden], values[hidden], minlength=len(grid.count)
    )[cell]
    count = mean(np.ones(len(salt)))
    at = np.stack([mean(places[:, k]) / count for k in (0, 1)], 1)
    table = dict(
        model=name,
        circle=group[cell],
        x=at[:, 0],
        y=at[:, 1],
        sea=part_of_the_sea(at),
        casts=count.astype(int),
        truth=mean(salt) / count,
    )
    if name == "nearest":
        near = cKDTree(places[~hidden]).query(at, NEAREST)[1]
        return pd.DataFrame(table | dict(said=salt[~hidden][near].mean(1)))
    settings, _, sea, lu, nodes, noise = fit.fitted(fit.MODELS[name], ~hidden)
    H = model.reads(sea, at)
    # the truth is a mean over casts, so a month with more of them counts for more: the sum of the squared shares, not 1 / months
    months = (
        pd.DataFrame(dict(cell=grid.of[hidden], month=day[hidden] // model.MONTH))
        .value_counts()
        .rename("casts")
        .reset_index()
    )
    shared = months["casts"].pow(2).groupby(months["cell"]).sum().to_numpy() / count**2
    of_the_mean = (mean(noise) / count) ** 2 * (
        shared if fit.MODELS[name].month else 1 / count
    )
    print(kind, name, part, settings, flush=True)
    return pd.DataFrame(
        table
        | dict(
            said=H @ nodes,
            sd=np.sqrt(model.spread(lu, H) ** 2 + of_the_mean),
            range=settings.range,
        )
    )


def rmse(squares):
    return float(np.sqrt(squares.mean()))


def summary(table):
    table["square"] = (table["said"] - table["truth"]) ** 2
    table["inside"] = np.abs(table["said"] - table["truth"]) < 2 * table["sd"]
    result = dict(
        groups=int(table["circle"].nunique()),
        cells={
            sea: int(((table["sea"] == sea) & (table["model"] == "water")).sum())
            for sea in SEAS
        },
    )
    for name, rows in table.groupby("model", sort=False):
        result[name] = {sea: rmse(some["square"]) for sea, some in rows.groupby("sea")}
        if name != "nearest":
            result[name] |= dict(
                inside={
                    sea: float(some["inside"].mean())
                    for sea, some in rows.groupby("sea")
                },
                ranges=sorted(set(rows["range"].round(0))),
            )
    # whole circles drawn again: the difference of the errors, first minus second
    rng, result["difference"] = np.random.default_rng(SEED), {}
    for sea in SEAS:
        some = (
            table[table["sea"] == sea]
            .groupby(["circle", "model"])["square"]
            .agg(["sum", "size"])
            .unstack()
        )
        draws = rng.integers(0, len(some), (DRAWS, len(some)))
        total, count = some["sum"], some["size"]["water"].to_numpy()[draws].sum(1)
        for first, second in (pair for pair in PAIRS if set(pair) <= set(result)):
            a, b = (
                np.sqrt(total[name].to_numpy()[draws].sum(1) / count)
                for name in (first, second)
            )
            result["difference"].setdefault(f"{first} - {second}", {})[sea] = (
                np.percentile(a - b, (2.5, 97.5)).tolist()
            )
    return result


if __name__ == "__main__":
    found = {}
    with ProcessPoolExecutor(4) as pool:
        for kind, names, name in (
            ("circles", WHOLE, "hidden"),
            ("cells", SINGLE, "single"),
        ):
            table = pd.concat(
                pool.map(
                    one,
                    [
                        (kind, model_name, part)
                        for model_name in names
                        for part in range(PARTS)
                    ],
                )
            )
            found[kind] = summary(table)
            table.drop(columns=["square", "inside"]).to_csv(
                model.HERE / f"fits/{name}.csv", index=False, float_format="%.5g"
            )
    model.save("hidden.json", found)
