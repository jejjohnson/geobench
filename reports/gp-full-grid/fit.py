"""The settings, the map, the patch and the tests of the page on a full grid.

    pixi run dvc repro reports/gp-full-grid/dvc.yaml:fit

Everything takes about a minute on four cores. No number here is drawn at random.
"""

import json
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from model import HERE, SPARE, Grid, depth_side, fit, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ORDERS = {order: name for order, name in CONFIG["orders"]}
WINDOW = CONFIG["window"]  # days, as long as the longer of the two silent spells
STARTS = CONFIG[
    "starts"
]  # first days of the hidden windows, all of them days with readings
MONTH = CONFIG["month"]  # days
MAP_DEPTHS = np.arange(*CONFIG["map_depths"])


def centred(table):
    return table - np.nanmean(table, axis=0)


def rows(job):
    """One hidden thermometer or one hidden window, with the settings fitted without it."""
    kind, which = job
    table, depths = readings()
    if kind == "depth":
        keep = (depths != SPARE) & (depths != which)
        seen, truth = table[:, keep], table[:, depths == which][:, 0]
        theta, _ = fit([centred(seen)], depths[keep])
        # nobody has measured the mean at this depth: a straight line between the neighbours' means
        level = np.interp(which, depths[keep], seen.mean(axis=0))
        mean, sd = (
            v[:, 0]
            for v in Grid(centred(seen), depths[keep], theta).predict(np.array([which]))
        )
        simple = {
            "neighbours": np.array(
                [np.interp(which, depths[keep], row) for row in seen]
            )
        }
        days, name = np.arange(len(table)), which
    else:
        days, at = np.arange(which, which + WINDOW), list(depths).index(SPARE)
        truth, seen = table[days, at], table.copy()
        seen[days, at] = np.nan
        theta, _ = fit([centred(seen)], depths)
        grid = Grid(centred(seen), depths, theta)
        level, (all_mean, all_sd) = np.nanmean(seen[:, at]), grid.fill()
        mine = np.isin(np.nonzero(grid.holes)[0], days)
        mean, sd = all_mean[mine], all_sd[mine]
        there = ~np.isnan(seen[:, at])
        simple = {
            "line": np.interp(days, np.flatnonzero(there), seen[there, at]),
            "neighbours": np.array(
                [
                    np.interp(SPARE, depths[[at - 1, at + 1]], row)
                    for row in seen[days][:, [at - 1, at + 1]]
                ]
            ),
        }
        name = SPARE
    sd = np.hypot(sd, np.exp(theta[2]))
    return pd.DataFrame(
        dict(
            hidden=kind,
            window=which,
            depth_m=name,
            day=days,
            truth=truth,
            guess=mean + level,
            sd=sd,
            **simple,
        )
    )


def settings(job):
    """The best settings and their score for: which thermometers, which days, and how rough the kernels are."""
    what, rough = job
    table, depths = readings()
    keep = np.full(len(depths), True) if what == "eleven" else depths != SPARE
    halves = [centred(half) for half in np.split(table[:, keep], 2)]
    tables = dict(first=halves[:1], second=halves[1:], shared=halves).get(
        what, [centred(table[:, keep])]
    )
    theta, score = fit(tables, depths[keep], rough)
    return what, rough, theta.tolist(), score


if __name__ == "__main__":
    table, depths = readings()
    ten = depths != SPARE
    best = (0.5, 0.5)
    fits = [(w, best) for w in ("eleven", "first", "second", "shared")] + [
        ("ten", r) for r in product(ORDERS, ORDERS)
    ]
    tests = [("depth", d) for d in depths[ten][1:-1]] + [("window", s) for s in STARTS]
    with Pool(4) as pool:
        found = pool.map(settings, fits, chunksize=1)
        hidden = pd.concat(pool.map(rows, tests, chunksize=1))
    folder = HERE / "fits"
    folder.mkdir(exist_ok=True)
    hidden.round(4).to_csv(folder / "hidden.csv", index=False)
    by_kernel = [
        dict(
            time=ORDERS[r[0]],
            depth=ORDERS[r[1]],
            score=s,
            memory_days=np.exp(t[0]),
            reach=np.exp(t[1]),
            noise_c=np.exp(t[2]),
        )
        for w, r, t, s in found
        if w == "ten"
    ]
    pd.DataFrame(by_kernel).round(3).to_csv(folder / "kernels.csv", index=False)
    kept = {w: dict(theta=t, score=s) for w, r, t, s in found if r == best}
    (folder / "settings.json").write_text(json.dumps(kept, indent=1) + "\n")

    # the map and the patterns of the ten complete thermometers
    theta = np.array(kept["ten"]["theta"])
    grid = Grid(centred(table[:, ten]), depths[ten], theta)
    mean, sd = grid.predict(MAP_DEPTHS)
    mean += np.interp(MAP_DEPTHS, depths[ten], table[:, ten].mean(axis=0))

    # the score, its two parts and its slope along the memory, with the other settings held
    memory = np.sort(np.r_[np.geomspace(5, 200, 60), np.exp(theta[0])])
    curve = []
    for days in memory:
        there = Grid(grid.Y, depths[ten], np.r_[np.log(days), theta[1:]])
        curve.append([*there.parts(), there.score(), there.gradient()[0]])

    # why the error bars are too wide: how alike two neighbours are from one day to the next, from one
    # month to the next, and for the model, which has one answer for both
    X = table[:, ten]
    alike = dict(
        day_to_day=np.corrcoef(np.diff(X, axis=0).T),
        monthly=np.corrcoef(X.reshape(-1, MONTH, X.shape[1]).mean(axis=1).T),
    )
    size = np.exp(theta[3:])
    alike["model"] = depth_side(
        depths[ten], depths[ten], theta, depths[ten]
    ) / np.outer(size, size)
    pairs = dict(upper_m=depths[ten][:-1], lower_m=depths[ten][1:]) | {
        name: np.diag(C, 1) for name, C in alike.items()
    }
    pd.DataFrame(pairs).round(3).to_csv(folder / "alike.csv", index=False)

    # the silent days, from all eleven
    patched = Grid(centred(table), depths, np.array(kept["eleven"]["theta"]))
    fill, fill_sd = patched.fill()
    np.savez_compressed(
        folder / "map.npz",
        depth=MAP_DEPTHS, mean=mean, sd=sd,
        gamma_t=grid.gamma_t[::-1], gamma_s=grid.gamma_s[::-1], in_time=grid.Q_t[:, ::-1][:, :40], in_depth=grid.Q_s[:, ::-1],
        memory=memory, curve=np.array(curve),
        silent=np.nonzero(patched.holes)[0], fill=fill + np.nanmean(table[:, depths == SPARE]), fill_sd=np.hypot(fill_sd, np.exp(patched.theta[2])),
    )  # fmt: skip
