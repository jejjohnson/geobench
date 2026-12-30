"""Two tests of the filter: at the crossings with five other satellites, and near an end.

    pixi run dvc repro reports/gp-periodic-grid/dvc.yaml:check

Writes `fits/crossings.csv` and `fits/ends.csv`.
"""

import numpy as np
import pandas as pd
from fit import SHAPE
from model import FIRST_GUESS, HERE, NAMES, line_guess, load_runs, ring_guess

from geobench.tutorials.runs import rms


HOURS = [3, 24]
BANDS = [0, 30, 60, 120, 240]  # km from the cut


def saved_settings():
    table = (
        pd.read_csv(HERE / "fits/settings.csv")
        .query("score_of == 'ring' and kernel == @SHAPE")
        .set_index("fitted_to")
    )
    return {"first": FIRST_GUESS} | {
        name: np.log(table.loc[name, NAMES].to_numpy(float))
        for name in ("page", "summer")
    }


def at_crossings(runs, settings):
    """How far each height at a crossing is from the reading of the other satellite."""
    table = pd.read_csv(HERE / "data/crossings.csv")
    noise = np.exp(settings["summer"][2])
    ours = {name: np.zeros(len(table)) for name in ("raw", "archive", *settings)}
    expected = {"raw": np.sqrt(2) * noise, "archive": np.nan}
    for i, part in table.groupby("run"):
        run = runs[i]
        for name in ("raw", "archive"):
            ours[name][part.index] = run[name][part["index"]]
        for name, theta in settings.items():
            guess, bar = ring_guess(theta, run["y"], run["step"])
            ours[name][part.index] = (run["mean"] + guess)[part["index"]]
            if i == 0:
                expected[name] = np.hypot(bar, np.exp(theta[2]))
    away = {name: height - table["height"].to_numpy() for name, height in ours.items()}
    rows = []
    for hours in HOURS:
        for where, runs_kept in (("summer", len(runs)), ("page", 1)):
            keep = (
                (table["hours"].abs() < hours) & (table["run"] < runs_kept)
            ).to_numpy()
            for name, miss in away.items():
                gain = (
                    pd.Series(miss[keep] ** 2 - away["archive"][keep] ** 2)
                    .groupby(table["run"][keep].to_numpy())
                    .sum()
                )
                bar = (
                    np.sqrt((gain**2).sum())
                    / keep.sum()
                    / (2 * rms(away["archive"][keep]))
                )  # whole passes vary together
                typical = np.median(np.abs(miss[keep])) / 0.6745
                rows.append(
                    [
                        where,
                        hours,
                        int(keep.sum()),
                        name,
                        rms(miss[keep]),
                        typical,
                        expected[name],
                        bar,
                    ]
                )
    columns = [
        "passes",
        "within_hours",
        "crossings",
        "height",
        "rms_cm",
        "typical_cm",
        "expected_cm",
        "bar_against_archive_cm",
    ]
    return pd.DataFrame(rows, columns=columns)


def near_a_cut(runs, theta):
    """Cut every stretch in the middle. The answers of the halves against the one of the whole stretch."""
    rows = []
    for i, run in enumerate(runs):
        y, step = run["y"], run["step"]
        whole = line_guess(theta, y, step)[0]
        middle = len(y) // 2
        for half, truth in (
            (y[:middle][::-1], whole[:middle][::-1]),
            (y[middle:], whole[middle:]),
        ):  # the cut comes first
            line, count = line_guess(theta, half, step)
            miss = np.stack([ring_guess(theta, half, step)[0] - truth, line - truth])
            km = step * np.arange(len(half))
            for low, high in zip(BANDS[:-1], BANDS[1:]):
                rows.append(
                    [
                        i == 0,
                        low,
                        high,
                        *np.mean(miss[:, (km >= low) & (km < high)] ** 2, axis=1),
                        count,
                    ]
                )
    table = pd.DataFrame(
        rows, columns=["page", "from_km", "to_km", "ring_cm", "line_cm", "rounds"]
    )
    out = {
        name: np.sqrt(part.groupby(["from_km", "to_km"])[["ring_cm", "line_cm"]].mean())
        for name, part in (("summer", table), ("page", table[table["page"]]))
    }
    out = pd.concat(out, names=["passes"]).reset_index()
    return out.assign(most_rounds=table["rounds"].max())


if __name__ == "__main__":
    runs, settings = load_runs(), saved_settings()
    crossings, ends = at_crossings(runs, settings), near_a_cut(runs, settings["summer"])
    crossings.to_csv(HERE / "fits/crossings.csv", index=False, float_format="%.4f")
    ends.to_csv(HERE / "fits/ends.csv", index=False, float_format="%.4g")
    print(crossings.to_string(), ends, sep="\n")
