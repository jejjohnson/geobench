"""Put the clouds of another day over a day that was seen well, and predict what is under them.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:hide

The days and the clouds are those of `rounds` in `dineof.py`, which runs first. In every round all that is hidden is
taken out of the table first; the means of the places and the patterns of DINEOF then come from the rest. The settings
are fitted once, on the table without anything that is hidden in any round.

Writes `fits/hidden.npz`, a row per hidden cell, and `fits/hidden.json`, the sums.
"""

import json

import numpy as np
from dineof import ROUNDS, rounds
from model import FLOOR, GUESS, HERE, Sheet, bay, centred, distances, fit, save
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS = CONFIG["draws"]  # gives an error bar to 12 %
WAYS = ("mean", "last", "line", "dineof", "day", "grid")


def since(seen):
    """Days since each cell was last seen, and until it is seen again (inf if never), on earlier and later days only."""
    days = np.arange(len(seen))[:, None]
    marks = np.where(seen, days, -np.inf)
    before = np.vstack(
        [np.full((1, seen.shape[1]), -np.inf), np.maximum.accumulate(marks)[:-1]]
    )
    marks = np.where(seen, days, np.inf)
    after = np.vstack(
        [
            np.minimum.accumulate(marks[::-1])[::-1][1:],
            np.full((1, seen.shape[1]), np.inf),
        ]
    )
    return days - before, after - days


def in_time(sheet, seen):
    """The last thing that was seen at each place, and the straight line to the next one. The mean where there is none."""
    ago, ahead = since(seen)
    day, place = np.indices(seen.shape)
    full = np.where(seen, sheet, 0.0)
    has, will = np.isfinite(ago), np.isfinite(ahead)
    last = np.where(has, full[(day - np.where(has, ago, 0)).astype(int), place], 0.0)
    following = np.where(
        will, full[(day + np.where(will, ahead, 0)).astype(int), place], 0.0
    )
    part = np.where(
        has & will, ago / np.where(has & will, ago + ahead, 1), np.where(has, 0.0, 1.0)
    )
    return last, np.where(has | will, (1 - part) * last + part * following, 0.0)


def fit_one_day(table, apart, start):
    """The settings of the model without memory, with the highest exact score: every day is a small dense problem."""

    def down(logs):
        reach, size, noise = np.exp(logs)
        k = size**2 * np.exp(-apart / reach)
        value, slopes = 0.0, np.zeros(3)
        for row in table:
            seen = np.isfinite(row)
            if not seen.any():
                continue
            part, near, y = k[np.ix_(seen, seen)], apart[np.ix_(seen, seen)], row[seen]
            root = cho_factor(part + noise**2 * np.eye(len(y)), lower=True)
            inverse, v = cho_solve(root, np.eye(len(y))), cho_solve(root, y)
            value -= 0.5 * (
                y @ v + 2 * np.log(np.diag(root[0])).sum() + len(y) * np.log(2 * np.pi)
            )
            both = np.outer(v, v) - inverse
            slopes += [
                0.5 * (both * part * near).sum() / reach,
                (both * part).sum(),
                noise**2 * np.trace(both),
            ]
        return -value / table.size, -slopes / table.size

    first = np.log([start["reach"], start["size"], start["noise"]])
    found = minimize(
        down,
        first,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (None, None), (np.log(FLOOR), None)],
    )
    reach, size, noise = np.exp(found.x).tolist()
    return {"reach": reach, "size": size, "noise": noise}, {
        "score": -found.fun * table.size
    }


def one_day(row, apart, settings):
    """The model with the readings of one day only: the best guess and its variance, from the full matrix."""
    k = settings["size"] ** 2 * np.exp(-apart / settings["reach"])
    seen = np.isfinite(row)
    if not seen.any():
        return np.zeros(len(row)), np.diag(k).copy()
    root = cho_factor(
        k[np.ix_(seen, seen)] + settings["noise"] ** 2 * np.eye(seen.sum()), lower=True
    )
    cross = k[:, seen]
    return cross @ cho_solve(root, row[seen]), np.diag(k) - (
        cross * cho_solve(root, cross.T).T
    ).sum(1)


def main():
    table, km, _ = bay()
    apart, hidden = distances(km), rounds(table)
    left, _ = centred(np.where(hidden.any(0), np.nan, table))
    settings, about = fit(left, apart, GUESS, say=True)
    alone, about_alone = fit_one_day(left, apart, settings)
    jobs, levels = [], []
    for r in range(ROUNDS):
        sheet, level = centred(np.where(hidden[r], np.nan, table))
        jobs.append(sheet)
        levels.append(level)
    with np.load(HERE / "fits" / "dineof.npz") as file:
        eofs, used = file["filled"], json.loads(str(file["chosen"]))
    rows = []
    for r, sheet in enumerate(jobs):
        seen, eof = np.isfinite(sheet), eofs[r]
        under, truth = hidden[r], (table - levels[r])[hidden[r]]
        last, line = in_time(sheet, seen)
        grid = Sheet(sheet, apart, settings).prepare()
        guess = grid.everywhere(grid.weights())[:, :, 0]
        spread = grid.draws(DRAWS, seed=r).var(axis=2, ddof=1)
        day = np.zeros_like(sheet), np.zeros_like(sheet)
        for d in np.flatnonzero(under.any(1)):
            day[0][d], day[1][d] = one_day(sheet[d], apart, alone)
        ago, ahead = since(seen)
        d, s = np.nonzero(under)
        rows.append(
            dict(
                round=np.full(len(d), r), day=d, place=s, truth=truth, ago=ago[under], ahead=ahead[under],
                mean=np.zeros(len(d)), last=last[under], line=line[under], dineof=eof[under],
                day_only=day[0][under], day_only_sd=np.sqrt(day[1][under] + alone["noise"] ** 2),
                grid=guess[under], grid_sd=np.sqrt(spread[under] + settings["noise"] ** 2),
            )
        )  # fmt: skip
        print(r, flush=True)
    cells = {name: np.concatenate([row[name] for row in rows]) for name in rows[0]}
    np.savez_compressed(
        HERE / "fits" / "hidden.npz",
        **{
            k: v.astype(np.float32) if v.dtype == float else v.astype(np.int16)
            for k, v in cells.items()
        },
    )
    save(
        "hidden.json",
        {
            "cells": len(cells["day"]),
            "grid": {"settings": settings, **about},
            "day": {"settings": alone, **about_alone},
            "dineof": used,
            **sums(cells),
        },
    )


def sums(cells):
    """Typical errors, by round, by how long a place had been hidden, and what two error bars hold."""
    columns = {
        way: cells["day_only" if way == "day" else way] - cells["truth"] for way in WAYS
    }

    def rms(keep):
        return {
            way: float(np.sqrt(np.mean(e[keep] ** 2))) for way, e in columns.items()
        }

    edges = [1, 2, 3, 5, 8, 12, np.inf]
    return {
        "all": rms(slice(None)),
        "by_round": [rms(cells["round"] == r) for r in range(ROUNDS)],
        "by_age": [
            {
                "from": a,
                "to": None if np.isinf(b) else b - 1,
                "cells": int(keep.sum()),
                **rms(keep),
            }
            for a, b in zip(edges[:-1], edges[1:], strict=True)
            if (keep := (cells["ago"] >= a) & (cells["ago"] < b)).any()
        ],
        "days_better_than_dineof": int(
            sum(
                np.mean(columns["grid"][keep] ** 2)
                < np.mean(columns["dineof"][keep] ** 2)
                for d in np.unique(cells["day"])
                if (keep := cells["day"] == d).any()
            )
        ),
        "days": len(np.unique(cells["day"])),
        "inside": {
            "grid": float(np.mean(np.abs(columns["grid"]) < 2 * cells["grid_sd"])),
            "day": float(np.mean(np.abs(columns["day"]) < 2 * cells["day_only_sd"])),
        },
    }


if __name__ == "__main__":
    main()
