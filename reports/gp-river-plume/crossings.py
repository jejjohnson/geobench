"""The noise without any GP: an ascending and a descending pass see the same cell within a day.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:crossings

In the difference of the two the salinity drops out, up to what the sea did in between, and √½ of its spread is the
noise of one reading. Also how far neighbouring cells of a difference are correlated.
"""

import json

import numpy as np
from model import HERE, WINDOWS, read

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


APART = CONFIG["apart"]  # days between the two passes, at most


def pairs(day):
    """The differences between two passes of different directions over a cell, with the cell and the time."""
    cell = day.row * 10_000 + day.column
    order = np.lexsort((day.where[:, 2], cell))
    a, b = order[:-1], order[1:]
    near = (
        (cell[a] == cell[b])
        & (day.where[b, 2] - day.where[a, 2] < APART)
        & (day.up[a] != day.up[b])
    )
    a, b = a[near], b[near]
    sign = np.where(day.up[a], 1.0, -1.0)
    return sign * (day.salinity[a] - day.salinity[b]), a, b


def correlation(day, gap, a):
    """Of the differences of two cells k steps apart, for one pair of passes: 25 km a step, k = 1 to 8."""
    centred, turn = gap - gap.mean(), np.round(2 * day.where[a, 2]).astype(int)
    at = {
        (t, i, j): d
        for t, i, j, d in zip(turn, day.row[a], day.column[a], centred, strict=True)
    }
    out = []
    for k in range(1, 9):
        both = [
            (d, at[other])
            for (t, i, j), d in at.items()
            for other in ((t, i + k, j), (t, i, j + k))
            if other in at
        ]
        out.append(float(np.corrcoef(np.array(both).T)[0, 1]))
    return out


if __name__ == "__main__":
    rows = []
    for first in WINDOWS:
        day = read(first)
        gap, a, b = pairs(day)
        middle = np.median(gap)
        rows.append(dict(
            first=str(first), pairs=len(gap), noise=float(gap.std() / np.sqrt(2)), robust=float(1.4826 * np.median(abs(gap - middle)) / np.sqrt(2)),
            shift=float(gap.mean()), claimed=float(np.sqrt((day.claimed[a] ** 2 + day.claimed[b] ** 2).mean() / 2)), claimed_middle=float(np.median(day.claimed)),
        ))  # fmt: skip
        print(rows[-1])
    whole = read(WINDOWS[5], every=1)
    gap, a, _ = pairs(whole)
    out = dict(rows=rows, correlation=correlation(whole, gap, a))
    print(np.round(out["correlation"], 2))
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/crossings.json").write_text(json.dumps(out, indent=1))
