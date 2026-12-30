"""The fits behind the figures: the usual map, the drift of a lost float, and the unknowns opened one by one.

    pixi run dvc repro reports/gp-every-unknown/dvc.yaml:fit

About twenty minutes on four cores: sixteen models with 270 readings, sampled side by side.
"""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from geobench.tutorials.settings import read_settings


for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"  # one core a model, set before numpy starts

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from model import (
    DRIFT,
    HERE,
    NODES,
    Everything,
    apart,
    around,
    load,
    north_of,
    project,
    readings,
    sample,
    where_was_it,
)  # noqa: E402


CONFIG = read_settings(__file__)


STEP = CONFIG["step"]  # km between two cells of the map
REACH = CONFIG["reach"]  # km: no map farther than this from every profile
DEEP = CONFIG["deep"]  # m: the water has to be there
SWEEPS, KEEP, SEED = (
    CONFIG["sweeps"],
    CONFIG["keep"],
    CONFIG["seed"],
)  # the first quarter of the sweeps is thrown away
SPANS = CONFIG["spans"]  # days hidden, to learn how a float drifts


def cells(places):
    """The cells of the map: a full grid of east and north, and which of them are deep sea near a profile."""
    east, north = np.arange(-1840, 1761, STEP), np.arange(-960, 841, STEP)
    grid = np.stack([a.ravel() for a in np.meshgrid(east, north)], -1)
    floor = pd.read_csv(HERE / "data/floor.csv")
    floor = floor[floor["lat"] <= -56.5]
    at = project(floor["lon"].to_numpy(), floor["lat"].to_numpy())
    nearest = np.concatenate(
        [apart(part, at).argmin(1) for part in np.array_split(grid, 20)]
    )
    return (
        east,
        north,
        grid,
        (floor["height_m"].to_numpy()[nearest] < DEEP)
        & (apart(grid, places).min(1) < REACH),
        floor["height_m"].to_numpy()[nearest] >= DEEP,
    )


def hidden_stretches(floats):
    """Floats that were located all the way, south of 60° S: the middle days, their places, and the fixes around the stretch."""
    found = {span: [] for span in SPANS}
    for span, (_, rows) in itertools.product(
        SPANS, floats[floats["fixed"] & (floats["lat"] < -60)].groupby("float")
    ):
        days, start = rows["day"].to_numpy(), 0
        while (end := np.searchsorted(days, days[start] + span)) < len(days):
            if np.diff(days[start : end + 1]).max() < 25 and end - start >= 4:
                middle = slice(
                    max(start + 1, (start + end) // 2 - 2),
                    min(end, (start + end) // 2 + 3),
                )
                known = pd.concat(
                    [rows.iloc[max(0, start - 3) : start + 1], rows.iloc[end : end + 4]]
                )
                found[span].append((rows.iloc[middle], known))
            start = end
    return found


def fit_drift(stretches):
    """The wander (km) and its memory (days) that say best where the hidden floats were."""

    def lost(logs):
        drift, total = DRIFT | dict(wander=np.exp(logs[0]), memory=np.exp(logs[1])), 0.0
        for hidden, known in itertools.chain(*stretches.values()):
            mean, low = where_was_it(
                hidden["day"].to_numpy(),
                known["day"].to_numpy(),
                known[["east", "north"]].to_numpy(),
                drift,
            )
            z = np.linalg.solve(low, hidden[["east", "north"]].to_numpy() - mean)
            total += 0.5 * np.sum(z**2) + 2 * np.log(np.diag(low)).sum()
        return total

    best = np.exp(
        minimize(
            lost,
            np.log([DRIFT["wander"], DRIFT["memory"]]),
            method="Nelder-Mead",
            options=dict(maxiter=40, xatol=0.01, fatol=0.1),
        ).x
    )
    rows = []
    for span, some in stretches.items():
        off, said = [], []
        for hidden, known in some:
            mean, low = where_was_it(
                hidden["day"].to_numpy(),
                known["day"].to_numpy(),
                known[["east", "north"]].to_numpy(),
            )
            j = len(mean) // 2
            off.append(hidden[["east", "north"]].to_numpy()[j] - mean[j])
            said.append(np.sqrt(np.sum(low[j] ** 2)))
        z = np.abs(np.array(off)) / np.array(said)[:, None]
        rows.append(
            (
                span,
                len(some),
                np.median(np.hypot(*np.array(off).T)),
                np.sqrt(np.mean(np.square(off))),
                np.mean(said),
                np.mean(z < 1),
                np.mean(z < 2),
            )
        )
    return best, pd.DataFrame(
        rows,
        columns=[
            "days",
            "stretches",
            "median_km",
            "real_sd_km",
            "said_sd_km",
            "within_1",
            "within_2",
        ],
    )


def best_settings(table, mean, factor, trend):
    """The settings with the highest score, at the places in the file."""

    def lost(logs):
        return -Everything(
            table, mean, factor, np.exp(logs), trend, False, False, False
        )(np.zeros(3 + len(NODES) + 2 * len(table)))

    run = minimize(
        lost,
        np.log(CONFIG["start"]),
        method="Nelder-Mead",
        options=dict(xatol=1e-4, fatol=1e-5, maxiter=400),
    )
    return np.exp(run.x), -run.fun


def open_up(job, sweeps=SWEEPS):
    """Sample one of the sixteen models and draw its map: (trend, settings, places, noise) say what is unknown."""
    flags, known, table, mean, factor, there = job
    model, rng = (
        Everything(table, mean, factor, known, *flags),
        np.random.default_rng([SEED, *flags]),
    )
    states = (
        [
            u
            for i, u in enumerate(sample(model, np.zeros(model.size), sweeps, rng))
            if i >= sweeps // 4
        ]
        if model.blocks
        else [np.zeros(model.size)]
    )
    logs = np.array([np.r_[model.unpack(u)[0], model(u)] for u in states])
    rough = np.array(
        [model.unpack(u)[0][2] * np.exp(model.unpack(u)[2]) for u in states]
    )
    some = states[:: max(len(states) // KEEP, 1)]
    means, variances, slopes = zip(*(model.predict(u, there) for u in some))
    slope = (
        [
            np.mean([s[0] for s in slopes]),
            np.sqrt(np.mean([s[1] for s in slopes]) + np.var([s[0] for s in slopes])),
        ]
        if flags[0]
        else [0.0, 0.0]
    )
    places = np.array([model.unpack(u)[1] for u in some]) if flags[2] else np.zeros(0)
    return (
        flags,
        np.mean(means, 0),
        np.sqrt(np.mean(variances, 0) + np.var(means, 0)),
        logs,
        rough,
        slope,
        places,
    )


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    floats, _ = load()
    table, mean, factor = readings()
    file = table[["east", "north"]].to_numpy()
    y, up = table["t300"].to_numpy(), north_of(file) / 100
    print(
        len(table),
        "profiles",
        table["float"].nunique(),
        "floats",
        (~table["fixed"]).sum(),
        "without a fix, gap",
        table.loc[~table["fixed"], "gap"].describe().round().to_dict(),
    )

    drift, calibration = fit_drift(hidden_stretches(floats))
    print("drift", drift, "\n", calibration.round(2).to_string())
    calibration.to_csv(HERE / "fits/drift.csv", index=False, float_format="%.3f")

    known, score = best_settings(table, mean, factor, False)
    with_trend, score_trend = best_settings(table, mean, factor, True)
    print("best settings", known, score, "with a trend", with_trend, score_trend)
    line, left = np.linalg.lstsq(np.stack([np.ones(len(y)), up], 1), y)[:2]
    plain = line[1], np.sqrt(left[0] / (len(y) - 2) / np.sum((up - up.mean()) ** 2))
    fixed = Everything(table, mean, factor, with_trend, True, False, False, False)
    slope = fixed.predict(np.zeros(fixed.size), file[:1])[2]
    print("slope, plain line", plain, "with a GP", slope[0], np.sqrt(slope[1]))

    east, north, grid, sea, land = cells(file)
    jobs = [
        (flags, known, table, mean, factor, grid[sea])
        for flags in itertools.product((False, True), repeat=4)
    ]
    jobs.sort(key=lambda job: -job[0][2])  # the long ones first
    out = dict(
        east=east,
        north=north,
        sea=sea,
        land=land,
        known=known,
        score=score,
        with_trend=with_trend,
        score_trend=score_trend,
        plain=plain,
        slope=[slope[0], np.sqrt(slope[1])],
        drift=drift,
    )
    with ProcessPoolExecutor(4) as pool:
        for flags, m, sd, logs, rough, s, places in pool.map(open_up, jobs):
            name = "".join(str(int(f)) for f in flags)
            out |= {
                f"mean_{name}": m.astype(np.float32),
                f"sd_{name}": sd.astype(np.float32),
                f"settings_{name}": logs,
                f"rough_{name}": rough.astype(np.float32),
                f"slope_{name}": s,
            }
            if flags[2]:
                out[f"places_{name}"] = places.astype(np.float32)
            print(
                name,
                "sd",
                sd.mean().round(3),
                "settings",
                np.percentile(logs[:, :3], [5, 50, 95], 0).round(3).tolist(),
                "noise",
                np.median(rough, 0)[[0, 4, 8, 11]].round(3),
                "slope",
                np.round(s, 3),
                flush=True,
            )
    np.savez_compressed(HERE / "fits/maps.npz", **out)
