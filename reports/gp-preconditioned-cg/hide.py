"""110 hidden cruises, predicted from the other 985.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:hide

Every tenth cruise is hidden, all its readings at once. The rivals see the same readings: the trend alone, one
yearly cycle per box of 5 degrees, and a GP with the same settings that sees only the year of the hidden cruise.
The error bars of the GP on all 20 years are for 300 of the hidden readings, since each needs a solve of its own.
"""

import json

import numpy as np
import pandas as pd
from model import (
    HERE,
    SEED,
    YEAR,
    Settings,
    around,
    hidden_cruises,
    kernel,
    ships,
    solve_all,
    times_kernel,
    trend,
)
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RANK, TOLERANCE, BARS, DRAWS = (
    CONFIG["rank"],
    CONFIG["tolerance"],
    CONFIG["bars"],
    CONFIG["draws"],
)


def box_cycles(seen, y, new, harmonics):
    """A mean and `harmonics` yearly waves per box of 5 degrees, held a little by a prior of 20 µatm."""
    names = lambda sea: np.floor(sea.lon / 5) * 100 + np.floor(sea.lat / 5)
    waves = lambda day: np.stack(
        [np.ones_like(day)]
        + [
            f(2 * np.pi * k * day / YEAR)
            for k in range(1, harmonics + 1)
            for f in (np.cos, np.sin)
        ],
        1,
    )
    out = np.zeros(len(new.day))
    for box in np.unique(names(new)):
        a, b = names(seen) == box, names(new) == box
        F = waves(seen.day[a])
        out[b] = waves(new.day[b]) @ np.linalg.solve(
            F.T @ F + (15 / 20) ** 2 * np.eye(F.shape[1]), F.T @ y[a]
        )
    return out


def year_alone(seen, y, new, s):
    """The dense GP of each year on its own: mean and variance of the field."""
    mean, var = np.zeros(len(new.day)), np.zeros(len(new.day))
    for year in np.unique(new.year):
        a, b = seen.year == year, new.year == year
        where = seen.where[a]
        root = cho_factor(
            kernel(where, where, s) + s.noise**2 * np.eye(a.sum()), lower=True
        )
        cross = kernel(where, new.where[b], s)
        mean[b], var[b] = (
            cross.T @ cho_solve(root, y[a]),
            s.variance - (cross * cho_solve(root, cross)).sum(0),
        )
    return mean, var


def compare(table, ways, rng):
    """The typical error of each way, and by how much the last one is better, with whole cruises drawn again."""
    square = table[ways].sub(table["truth"], axis=0) ** 2
    sums, counts = (
        square.groupby(table["cruise"]).sum().to_numpy(),
        table.groupby("cruise").size().to_numpy(),
    )
    draw = rng.integers(len(counts), size=(DRAWS, len(counts)))
    again = np.sqrt(sums[draw].sum(1) / counts[draw].sum(1)[:, None])
    rows = {}
    for k, way in enumerate(ways):
        gain = np.percentile(again[:, k] - again[:, -1], (2.5, 97.5))
        rows[way] = dict(
            rmse=np.sqrt(square[way].mean()),
            bar=again[:, k].std(),
            gain_of_last=[*gain],
            cruises_won_by_last=int((sums[:, -1] < sums[:, k]).sum()),
        )
    return rows


if __name__ == "__main__":
    s = Settings(
        **json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    )
    sea = ships()
    rng = np.random.default_rng(SEED)
    away = hidden_cruises(sea)
    seen, new = sea.pick(~away), sea.pick(away)
    line = trend(seen)
    y, truth = around(seen, line), around(new, line)
    table = pd.DataFrame(dict(cruise=new.cruise, year=new.year, truth=truth, trend=0.0))
    for harmonics in (1, 2):
        table[f"box_{harmonics}"] = box_cycles(seen, y, new, harmonics)
    table["alone"], table["alone_var"] = year_alone(seen, y, new, s)
    some = np.sort(rng.choice(len(truth), BARS, replace=False))
    cross = kernel(seen.where, new.where[some], s)
    v, left = solve_all(seen.where, np.column_stack([y, cross]), s, RANK, TOLERANCE)
    table["all"] = times_kernel(new.where, seen.where, s, v[:, :1])[:, 0]
    table["all_var"] = np.nan
    table.loc[some, "all_var"] = s.variance - (cross * v[:, 1:]).sum(0)
    # 2016 alone from products, against the dense one
    a, b = seen.year == 2016, new.year == 2016
    w, _ = solve_all(seen.where[a], y[a], s, 1600, TOLERANCE)
    off = kernel(new.where[b], seen.where[a], s) @ w[:, 0] - table["alone"][b]
    table.to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.4f")

    said = dict(
        cruises=len(set(new.cruise)),
        readings=len(truth),
        readings_2016=int(b.sum()),
        rows=compare(table, ["trend", "box_1", "box_2", "alone", "all"], rng),
    )
    square = (table[["alone", "all"]].sub(table["truth"], axis=0)) ** 2
    for way in square:
        inside = square[way] <= 4 * (table[f"{way}_var"] + s.noise**2)
        said["rows"][way]["inside"] = inside[table["all_var"].notna()].mean()
        said["rows"][way]["rmse_2016"] = np.sqrt(square[way][b].mean())
    said["inside_of_alone_everywhere"] = (
        square["alone"] <= 4 * (table["alone_var"] + s.noise**2)
    ).mean()
    said["products_against_dense_2016"] = dict(
        largest=np.abs(off).max(), typical=np.sqrt((off**2).mean())
    )
    said["steps"] = len(left) - 1
    (HERE / "fits/hidden.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    print(json.dumps(said, indent=1, default=float))
