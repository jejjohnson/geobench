"""Does the alarm find a jump? Jumps planted in years that the fit has not seen, and then the real record.

pixi run python reports/gp-coast-state-space/jumps.py
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES = CONFIG["sizes"]  # cm
TRIALS = CONFIG["trials"]  # for each gauge and size
YEAR, EDGE, WEEK = (
    365,
    CONFIG["edge"],
    7,
)  # days: the record of a trial, how far a jump stays from its ends, and a hit
APART = CONFIG["apart"]  # days between two finds of the same gauge in the real record
EXAMPLE = CONFIG["example"]


def gains(way, y, settings):
    """(days, gauges), the nats that a jump would gain, and its size in cm: with all gauges, or each on its own."""
    if way != "alone":
        sea = model.coast(settings[way]["settings"])
        return model.jumps(sea, model.filter(sea, y), y)
    return model.one_by_one(settings, y, model.jumps, axis=1)


def trial(job):
    way, g, size, seed, settings = job
    # the same years, days and signs for every size and every way
    rng = np.random.default_rng([seed, g])
    table = model.anomalies().loc[model.LAST_FIT_DAY :].iloc[1:].to_numpy()
    while True:
        first = rng.integers(len(table) - YEAR)
        y = table[first : first + YEAR].copy()
        if np.isfinite(y[:, g]).mean() > 0.9:
            break
    day, sign = int(rng.integers(EDGE, YEAR - EDGE)), rng.choice([-1, 1])
    y[day:, g] += sign * size
    gain, said = gains(way, y, settings)
    gain = gain[EDGE : YEAR - EDGE]
    at, who = np.unravel_index(gain.argmax(), gain.shape)
    at += EDGE
    return dict(
        way=way,
        gauge=g,
        size=size,
        seed=seed,
        found=who,
        off=int(at) - day,
        gain=float(gain.max()),
        said=float(said[at, who]),
        planted=float(sign * size),
    )


def largest(gain, size, table, n):
    """The highest gains of the record, one for each gauge and `APART` days."""
    rows, gain = [], gain.copy()
    for _ in range(n):
        at, g = np.unravel_index(gain.argmax(), gain.shape)
        # the shortest set of days that holds 95 % of the chance, if there was one jump at this gauge within a year of it
        around = slice(max(0, at - YEAR), at + YEAR)
        chance = np.exp(gain[around, g] - gain[at, g])
        days = np.sort(
            np.argsort(-chance)[
                : int(
                    np.searchsorted(
                        np.cumsum(np.sort(chance)[::-1]) / chance.sum(), 0.95
                    )
                )
                + 1
            ]
        )
        rows.append(
            dict(
                date=str(table.index[at].date()),
                gauge=table.columns[g],
                gain=float(gain[at, g]),
                cm=float(size[at, g]),
                days=int(days[-1] - days[0] + 1),
            )
        )
        gain[max(0, at - APART) : at + APART + 1, g] = -np.inf
    return rows


def afterwards(find, table, theta):
    """What one gauge read above the map of the other eleven, cm: before a find, at its worst, weeks later, and over a year."""
    at, g = table.index.get_loc(find["date"]), list(table.columns).index(find["gauge"])
    first = max(0, at - 400)
    y = table.to_numpy()[first : at + 401].copy()
    seen, at = y[:, g].copy(), at - first
    y[:, g] = np.nan
    sea = model.coast(theta)
    above = seen - model.smooth(sea, model.filter(sea, y), y)[0][:, sea.at[0, g]]
    near = above[at - 2 : at + 5]
    mean = lambda part: float(np.nanmean(part)) if np.isfinite(part).any() else None  # noqa: E731  (None: the record ends too soon)
    return dict(
        before=mean(above[max(0, at - 30) : at - 5]), worst=float(near[np.nanargmax(np.abs(near))]), after=mean(above[at + 15 : at + 61]),
        year_before=mean(above[max(0, at - 365) : at - 5]), year_after=mean(above[at + 15 : at + 366]),
    )  # fmt: skip


if __name__ == "__main__":
    settings = json.loads((model.HERE / "fits/settings.json").read_text())
    ways = ("drift", "north", "alone")
    jobs = [
        (way, g, size, seed, settings)
        for way in ways
        for size in SIZES
        for g in range(len(model.KM))
        for seed in range(TRIALS)
    ]
    with ProcessPoolExecutor(4) as pool:
        trials = pd.DataFrame(pool.map(trial, jobs, chunksize=20))
    trials["hit"] = (trials["found"] == trials["gauge"]) & (trials["off"].abs() <= WEEK)
    trials.round(3).to_csv(model.HERE / "fits/planted.csv", index=False)
    table = model.anomalies()
    y, real, keep = table.to_numpy(), {}, {}
    # the drift of the planted jumps was fitted up to 2018, and the one that searches the real record on all of it
    for way, fit in (("drift", "drift_all"), ("north", "north")):
        gain, size = gains(fit, y, settings)
        real[way] = largest(gain, size, table, 12)
        keep[way] = gain.astype(np.float32)
    real["drift"] = [
        find | afterwards(find, table, settings["north"]["settings"])
        for find in real["drift"]
    ]
    first = table.index.get_loc(EXAMPLE["first"])
    planted = y[first : first + YEAR].copy()
    g = list(table.columns).index(EXAMPLE["gauge"])
    planted[EXAMPLE["day"] :, g] += EXAMPLE["size"]
    example = {way: gains(way, planted, settings) for way in ("drift", "alone")}
    np.savez_compressed(
        model.HERE / "fits/jumps.npz",
        planted=planted,
        **{f"example_{k}": v[0] for k, v in example.items()},
        **{f"example_size_{k}": v[1] for k, v in example.items()},
        **{f"real_{k}": v for k, v in keep.items()},
    )
    (model.HERE / "fits/jumps.json").write_text(
        json.dumps(dict(real=real, example=EXAMPLE), indent=1) + "\n"
    )
    print(
        trials.groupby(["way", "size"]).agg(
            hit=("hit", "mean"),
            gauge=("found", lambda f: (f == trials.loc[f.index, "gauge"]).mean()),
            gain=("gain", "median"),
        )
    )
    print(pd.DataFrame(real["drift"]), pd.DataFrame(real["north"]), sep="\n")
