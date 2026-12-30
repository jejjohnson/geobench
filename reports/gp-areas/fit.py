"""Four guesses of the share of hot days of each sea, and their score against the satellite.

    pixi run dvc repro reports/gp-areas/dvc.yaml:fit

Every model is fitted with every day of the year, and with every tenth day, where hot days in a row count
less. The tenth day can start on ten days, and each start is a fit of its own: `fits/scores.csv` and
`fits/settings.csv` have a row for each, and `fits/seas.csv` holds the guesses of the first start.
`fits/sources.csv` says where the counts and the satellite part: the thermometer, the place or the days.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from model import HERE, SDS, SHARES, counts, fit, map_of_seas, truth

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


MODELS = {
    "divide": None,
    "none": np.zeros(1),
    "map": np.ones(1),
    "both": SHARES,
}  # the values of φ that each may use
APART = CONFIG["apart"]  # days between two readings of the thinned record
GROUPS = CONFIG["groups"]


def divide(n, y):
    """Hot days over days, with the usual error of a share."""
    p = np.divide(y, n, out=np.full(len(n), np.nan), where=n > 0)
    sd = np.sqrt(p * (1 - p) / np.maximum(n, 1))
    return dict(mean=p, sd=sd, low=p - 1.96 * sd, high=p + 1.96 * sd)


def guess(name, n, y):
    _, part, W = map_of_seas()
    return divide(n, y) if name == "divide" else fit(n, y, part, W, shares=MODELS[name])


def score(found, share, here):
    here = here & np.isfinite(found["mean"])
    miss = (found["mean"] - share)[here]
    inside = ((share >= found["low"]) & (share <= found["high"]))[here]
    return dict(
        seas=here.sum(),
        rms=np.sqrt((miss**2).mean()),
        bias=miss.mean(),
        inside=inside.mean(),
        width=(found["high"] - found["low"])[here].mean(),
    )


def one(job):
    """One model on one record: its row per sea, its settings and its scores."""
    every, first, name = job
    share, days = truth(), counts()[0]
    n, y, _ = counts(every, first)
    found, label = guess(name, n, y), dict(every=every, first=first, model=name)
    settings = {}
    if name != "divide":
        for axis, key, values in (
            (0, "part_sd", SDS),
            (1, "sd", SDS),
            (2, "share", MODELS[name]),
        ):
            settings[key] = (
                found["weights"].sum(tuple(k for k in range(3) if k != axis)) @ values
            )
    scores = [
        dict(label, group=group, **score(found, share, (days >= low) & (days <= high)))
        for group, (low, high) in GROUPS.items()
        if name != "divide" or high
    ]
    return (
        {
            key: found[key]
            for key in ("mean", "sd", "low", "high", "eta", "eta_sd")
            if key in found
        },
        dict(label, **settings),
        scores,
    )


def sources():
    """The gap between a count and the satellite's year, in three steps, for each group of seas."""
    _, _, drawn = counts()
    area = pd.read_csv(HERE / "data/satellite.csv.gz").rename(columns={"hot": "area"})
    drawn = drawn.assign(place=drawn.satellite_c > drawn.limit_c).merge(
        area, on=["day", "sea"]
    )
    mean = (
        drawn.groupby("sea")[["hot", "place", "area"]]
        .mean()
        .assign(
            year=truth()[np.sort(drawn.sea.unique())], n=drawn.groupby("sea").size()
        )
    )
    steps = {
        "thermometer": ("hot", "place"),
        "place": ("place", "area"),
        "days": ("area", "year"),
        "all": ("hot", "year"),
    }
    rows = []
    for group, (low, high) in GROUPS.items():
        for step, (a, b) in steps.items() if high else ():
            gap = (mean[a] - mean[b])[mean.n.between(low, high)]
            rows.append(
                dict(
                    group=group,
                    step=step,
                    rms=np.sqrt((gap**2).mean()),
                    bias=gap.mean(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    seas, part, _ = map_of_seas()
    jobs = [
        (every, first, name)
        for every, first in [(1, 0), *((APART, k) for k in range(APART))]
        for name in MODELS
    ]
    with ProcessPoolExecutor(4) as pool:
        done = dict(zip(jobs, pool.map(one, jobs), strict=True))
    table = dict(
        sea=np.arange(len(part)),
        name=[s["name"] for s in seas["seas"][: len(part)]],
        part=part,
        satellite=truth(),
    )
    for every, tag in ((1, "all"), (APART, "tenth")):
        n, y, _ = counts(every)
        table |= {f"{tag}_days": n, f"{tag}_hot": y.astype(int)}
        table |= {
            f"{tag}_{name}_{key}": v
            for name in MODELS
            for key, v in done[every, 0, name][0].items()
        }
    (HERE / "fits").mkdir(exist_ok=True)
    pd.DataFrame(table).round(5).to_csv(HERE / "fits/seas.csv", index=False)
    pd.DataFrame([s for _, s, _ in done.values() if "sd" in s]).round(4).to_csv(
        HERE / "fits/settings.csv", index=False
    )
    pd.DataFrame([row for *_, rows in done.values() for row in rows]).round(4).to_csv(
        HERE / "fits/scores.csv", index=False
    )
    sources().round(4).to_csv(HERE / "fits/sources.csv", index=False)
