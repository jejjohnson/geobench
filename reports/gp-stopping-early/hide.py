"""Hide one satellite at a time on the twelve test days, and predict what it saw with solvers that had two seconds.

The counts of directions are what fits into about two seconds on the storm day (`fits/storm.json`), map included.
"""

import json

import numpy as np
import pandas as pd
from model import HERE, Stopped, covariance, days, kernel, readings, scaled, settings
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEPS, READ, MORE, EVERY = (
    CONFIG["steps"],
    CONFIG["read"],
    CONFIG["more"],
    CONFIG["every"],
)
FEW = CONFIG["few"]  # every so many readings, what fits into a fifth of a second
Z = CONFIG["z"]  # half the width of a 95 % bar, in standard deviations


def without_each(theta, a, height, satellite):
    """For each satellite, the exact mean (as a share, less one) and variance of its places from all the others, and their mean height.

    One inverse for the day gives them all: with H the hidden rows, the variance of y_H is [(A⁻¹)_HH]⁻¹ and its mean is
    y_H − [(A⁻¹)_HH]⁻¹ (A⁻¹ y)_H. The mean height is the one of the other satellites, so y differs from case to case.
    """
    inverse = cho_solve(
        cho_factor(covariance(theta, a), lower=True, overwrite_a=True),
        np.eye(len(a)),
        overwrite_b=True,
    )
    on_height, on_one = inverse @ height, inverse.sum(axis=1)
    out = {}
    for s in np.unique(satellite):
        h = satellite == s
        typical = height[~h].mean()
        block = np.linalg.inv(inverse[np.ix_(h, h)])
        y = height / typical - 1
        out[s] = (
            y[h] - block @ (on_height / typical - on_one)[h],
            np.diag(block) - theta["noise"] ** 2,
            typical,
        )
    return out


def row(way, truth, mean, variance, typical, noise, exact=None):
    """Scores at the hidden readings, in m; `variance` is the one of the waves, and the bar for a reading adds its noise."""
    sd = typical * np.sqrt(np.maximum(variance, 0) + noise**2)
    said = typical * (1 + mean)
    off = said - truth
    out = dict(
        way=way,
        square=(off**2).mean(),
        bias=off.mean(),
        inside=(np.abs(off) < Z * sd).mean(),
        width=2 * Z * sd.mean(),
    )
    if exact is not None:
        # the distance to the finished answer, against the part of the bar from stopping
        gap = np.abs(said - exact[2] * (1 + exact[0]))
        work = np.sqrt(np.maximum(typical**2 * variance - exact[2] ** 2 * exact[1], 0))
        out |= dict(
            gap_square=(gap**2).mean(),
            work_square=(work**2).mean(),
            gap_inside=(gap < Z * work + 1e-9).mean(),
        )
    return out


def one_day(theta, day):
    rows, satellite = readings(day)
    height, a, noise = rows[:, 3], scaled(theta, rows), theta["noise"]
    # thinned before one satellite is hidden, so that one inverse serves them all
    thin = {
        f"every {k}": without_each(theta, a[::k], height[::k], satellite[::k])
        for k in (EVERY, FEW)
    }
    finished = without_each(theta, a, height, satellite)
    A = covariance(theta, a)
    out = []
    for s in np.unique(satellite):
        h = satellite == s
        truth, seen, typical = height[h], ~h, height[~h].mean()
        y, exact = height[seen] / typical - 1, finished[s]
        A_seen, cross = A[np.ix_(seen, seen)], kernel(theta, a[h], a[seen])
        found = [
            row(
                "mean",
                truth,
                np.zeros(h.sum()),
                np.full(h.sum(), y.var() - noise**2),
                typical,
                noise,
            )
        ]
        found.append(row("finish", truth, *exact, noise))
        for name, (reads, steps) in {"steps": (0, STEPS), "both": (READ, MORE)}.items():
            solve = Stopped(theta, a[seen], y, reads + steps)
            for _ in range(reads):
                solve.read()
            for _ in range(steps):
                solve.step(A_seen)
            mean, total = (v[:, -1] for v in solve.map(cross))
            found.append(
                row(f"{name}, total bar", truth, mean, total, typical, noise, exact)
            )
            found.append(
                row(f"{name}, usual bar", truth, mean, exact[1], typical, noise)
            )
        for k in (EVERY, FEW):
            # the same hidden readings as the thinned solve has: every k-th
            mine = np.flatnonzero(h) % k == 0
            found.append(
                row(
                    f"every {k}",
                    truth[mine],
                    *thin[f"every {k}"][s],
                    noise,
                    (exact[0][mine], exact[1][mine], typical),
                )
            )
        out += [
            dict(
                day=day,
                satellite=int(s),
                hidden=int(h.sum()),
                mean_height=height.mean(),
                highest=height.max(),
                **one,
            )
            for one in found
        ]
    return out


def summary(table):
    """Every hidden satellite counts the same."""
    each = table.groupby("way")[
        ["square", "bias", "inside", "width", "gap_square", "work_square", "gap_inside"]
    ].mean()
    for name in ("square", "gap_square", "work_square"):
        each[name] = np.sqrt(each[name])
    return each.rename(
        columns={"square": "error", "gap_square": "gap", "work_square": "work"}
    )


if __name__ == "__main__":
    theta = settings()
    found = []
    for day in days(2):
        found += one_day(theta, day)
        print(day, len(found), flush=True)
    table = pd.DataFrame(found)
    table.to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.6g")
    out = dict(
        all=json.loads(summary(table).to_json(orient="index")),
        cases=int(table.groupby(["day", "satellite"]).ngroups),
        hidden=int(table[table.way == "finish"].hidden.sum()),
    )
    (HERE / "fits/hidden.json").write_text(json.dumps(out, indent=1) + "\n")
    print(summary(table).round(3).to_string())
