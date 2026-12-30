"""Hide whole missions, one group at a time, and predict everything they measured.

A hidden reading would be given away by its neighbours from the same satellite, minutes earlier. For the summaries the
sums of the hidden readings are taken away from the sums of all, so no other reading is touched again. The settings are
those of `fit.py`, from all missions, for every way alike, and so is the mean that the summaries take off. `python hide.py waves` or `python hide.py others` writes
`fits/hidden_<part>.npz`: the prediction of every reading by every way (mean and standard deviation in K, the latter with
the noise). `python hide.py score` writes `fits/hidden.json`, the scores.
"""

import sys
import time

import numpy as np
from model import (
    HERE,
    NORTH,
    cap_summary,
    day_of,
    exact,
    readings,
    save,
    settings,
    summary,
)
from scipy.spatial import cKDTree


GROUPS = {
    "COSMIC-2": ["cosmic2"],
    "Metop": ["metop"],
    "Spire": ["spire"],
    "GeoOptics": ["geoopt"],
    "KOMPSAT-5": ["kompsat5"],
    "TerraSAR-X, TanDEM-X and PAZ": ["paz", "tsx", "tdx"],
}
WAYS = dict(  # one size after the other, so that its sums are made once
    small=("small", "small"),
    small_prior=("small", "small_prior"),
    large=("large", "large"),
    large_prior=("large", "large_prior"),
    large_thin=("large", "thin"),
    north=("north", "north"),
    north_thin=("north", "thin"),
)
PLACES = {
    "globe": -1.0,
    "north of 50° N": np.sin(np.radians(50)),
    "20° S to 20° N": None,
}


def groups():
    with np.load(HERE / "data/warming.npz") as data:
        names, mission = data["missions"].tolist(), data["mission"][~data["strange"]]
    return np.array(
        [
            next(i for i, group in enumerate(GROUPS.values()) if name in group)
            for name in names
        ]
    )[mission]


def by_waves(places, days, y, group):
    """The summaries. The one for the north sees and predicts the readings north of 40° N only, around their own mean."""
    found, sums = {}, {}
    for way, (size, chosen) in WAYS.items():
        started, theta = time.perf_counter(), settings(chosen)
        mine = places[:, 2] > NORTH if size == "north" else np.ones(len(y), bool)
        middle = y[mine].mean()
        waves = cap_summary(theta) if size == "north" else summary(size)
        kind = (
            way if size == "north" else size
        )  # these sums don't know the settings, so the ways of one size share them
        if kind not in sums:
            sums = {
                kind: [
                    waves.pass_over(places[i], days[i], y[i] - middle)
                    for i in (mine & (group == g) for g in range(len(GROUPS)))
                ]
            }
        out = np.full((2, len(y)), np.nan)
        for g in range(len(GROUPS)):
            hidden, rest = (
                mine & (group == g),
                [s for i, s in enumerate(sums[kind]) if i != g],
            )
            left = (
                sum(s[0] for s in rest),
                *(sum(s[k] for s in rest) for k in (1, 2, 3)),
            )
            mean, variance = waves.solve(
                theta, left, prior=chosen.endswith("prior")
            ).map(places[hidden], days[hidden])
            out[:, hidden] = mean + middle, np.sqrt(variance + theta["noise"] ** 2)
        found[way] = out
        print(way, waves.M, round(time.perf_counter() - started, 1), "s", flush=True)
    return found


def by_others(places, days, y, group):
    """The mean of the day in a belt of 10° latitude, the nearest reading, and each day alone with the full table."""
    theta, reach, memory = (
        settings("days"),
        settings("thin")["reach"],
        settings("thin")["memory"],
    )
    alone = theta | dict(memory=1.0)
    belt = (
        np.floor((np.degrees(np.arcsin(places[:, 2])) + 90) / 10)
        .clip(0, 17)
        .astype(int)
    )
    day = day_of(days)
    cell, spot = day * 18 + belt, np.c_[places / reach, days / memory]
    found = {way: np.full((2, len(y)), np.nan) for way in ("belt", "nearest", "days")}
    for g in range(len(GROUPS)):
        hidden = group == g
        count, total = (
            np.bincount(cell[~hidden], w, 25 * 18) for w in (None, y[~hidden])
        )
        found["belt"][0, hidden] = np.where(
            count > 0, total / np.maximum(count, 1), y[~hidden].mean()
        )[cell[hidden]]
        found["nearest"][0, hidden] = y[~hidden][
            cKDTree(spot[~hidden]).query(spot[hidden])[1]
        ]
        for d in range(25):
            new, seen = hidden & (day == d), ~hidden & (day == d)
            if not new.any():
                continue
            middle = y[seen].mean()
            _, mean, variance = exact(
                alone,
                places[seen],
                np.zeros(seen.sum()),
                y[seen] - middle,
                places[new],
                np.zeros(new.sum()),
            )
            found["days"][:, new] = (
                mean + middle,
                np.sqrt(variance + theta["noise"] ** 2),
            )
        print("without", list(GROUPS)[g], flush=True)
    return found


def judged(off, sd):
    out = dict(error=float(np.sqrt(np.mean(off**2))), readings=len(off))
    if np.isnan(sd).any():
        return out
    nats = -0.5 * (off / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)
    return out | dict(
        inside=float(np.mean(np.abs(off) < 1.96 * sd)),
        bar=float(np.sqrt(np.mean(sd**2))),
        nats=float(np.mean(nats)),
    )


if __name__ == "__main__":
    places, days, kelvin, _ = readings()
    group = groups()
    if sys.argv[1] != "score":
        found = dict(waves=by_waves, others=by_others)[sys.argv[1]](
            places, days, kelvin, group
        )
        np.savez_compressed(
            HERE / f"fits/hidden_{sys.argv[1]}.npz",
            **{k: v.astype(np.float32) for k, v in found.items()},
        )
    else:
        out = {}
        for part in ("others", "waves"):
            with np.load(HERE / f"fits/hidden_{part}.npz") as data:
                for way in data.files:
                    mean, sd = data[way].astype(float)
                    out[way] = {}
                    for name, low in PLACES.items():
                        where = (
                            np.abs(places[:, 2]) < np.sin(np.radians(20))
                            if low is None
                            else places[:, 2] > low
                        )
                        if np.isnan(
                            mean[where]
                        ).any():  # the summary of the north knows nothing of the rest
                            continue
                        out[way][name] = judged((kelvin - mean)[where], sd[where])
                        out[way][name]["by_group"] = {
                            k: judged(
                                (kelvin - mean)[where & (group == g)],
                                sd[where & (group == g)],
                            )
                            for g, k in enumerate(GROUPS)
                            if (where & (group == g)).any()
                        }
        save("hidden", out)
        for way, rows in out.items():
            print(
                way,
                {
                    k: {n: round(x, 3) for n, x in v.items() if n != "by_group"}
                    for k, v in rows.items()
                },
            )
