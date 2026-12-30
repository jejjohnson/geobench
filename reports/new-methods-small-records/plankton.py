"""The carbon that plankton fixes off Bermuda in a day, from the chlorophyll at the surface.

pixi run dvc repro reports/new-methods-small-records/dvc.yaml:plankton
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geobench.kb.backends.numpy.fields import monthly_departures
from geobench.tutorials.benches import judge, period_of, score, write_bench
from geobench.tutorials.sea import (
    column_production,
    daylight,
    growth_per_chlorophyll,
    lit_depth,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = read_settings(__file__)
DAY = pd.Timedelta("1D")


def added_up(profile):
    """The growth of a profile between the surface and the floor [mg m⁻² d⁻¹], or NaN."""
    profile = profile.groupby("depth").growth.mean()
    if (
        len(profile) < CONFIG["bottles_at_least"]
        or profile.index[-1] < CONFIG["deepest"]
    ):
        return np.nan
    depths = np.append(np.arange(0.0, CONFIG["floor"]), CONFIG["floor"])
    return np.trapezoid(np.interp(depths, profile.index, profile), depths)


def nearest(times, table, column):
    """The mean of a cruise's surface bottles that is nearest to each time, or NaN."""
    means = table.groupby(table.time.dt.floor("D")).agg(
        time=("time", "mean"), value=(column, "mean")
    )
    gaps = np.abs(times.to_numpy()[:, None] - means.time.to_numpy()) / DAY
    best = gaps.argmin(axis=1)
    return np.where(
        gaps.min(axis=1) <= CONFIG["apart"], means.value.to_numpy()[best], np.nan
    )


def main():
    production, pigments, bottles = (
        pd.read_csv(HERE / f"data/{name}.csv", parse_dates=["time"])
        for name in ("production", "pigments", "bottles")
    )
    profiles = production.groupby(production.time.dt.floor("D"))
    table = pd.DataFrame(
        dict(
            read=profiles.apply(added_up, include_groups=False),
            time=profiles.time.first(),
        )
    )
    density = 1.025e-3  # from ng of chlorophyll in a kg of sea water to mg in a m³
    table["chlorophyll"] = density * nearest(table.time, pigments, "chlorophyll")
    table["temperature"] = nearest(table.time, bottles, "temperature")
    table = table.dropna()
    table = table[(table.read > 0) & (table.chlorophyll > 0)]
    # the broken variant: the chlorophyll of the profile nearest to half a year later or earlier
    days = (table.time.to_numpy() - table.time.to_numpy()[:, None]) / DAY
    off = np.abs(np.abs(days) - CONFIG["shift"])
    other = table.chlorophyll.to_numpy()[off.argmin(axis=1)]
    print(
        f"the wrong season is at most {off.min(axis=1).max():.0f} days from half a year away"
    )

    split = period_of(table.time.dt.year, CONFIG["periods"])
    keep = split > 0
    table, split, other = table[keep], split[keep], other[keep]
    length, energy = daylight(
        table.time.dt.dayofyear.to_numpy(),
        read_settings(HERE / "fetch_data.py")["station"][0],
    )
    light = CONFIG["clear"] * CONFIG["visible"] * energy

    def model(chlorophyll, best):
        return np.log(
            column_production(chlorophyll, best, light, lit_depth(chlorophyll), length)
        )

    truth = np.log(table.read.to_numpy())
    greenness, best = (
        table.chlorophyll.to_numpy(),
        growth_per_chlorophyll(table.temperature.to_numpy()),
    )
    says = dict(model=model(greenness, best))
    unscaled = dict(
        scaled=says["model"],
        no_warmth=model(greenness, best.mean()),
        wrong_season=model(other, best),
    )
    month = table.time.dt.month.to_numpy()
    says |= {name: np.empty_like(truth) for name in ("usual", *unscaled)}
    for k in np.unique(split):
        out = split == k
        # one factor for the whole record, from the other years: the mean of the logarithm
        for name, value in unscaled.items():
            says[name][out] = value[out] + (truth - value)[~out].mean()
        says["usual"][out] = (
            truth - monthly_departures(truth[:, None], month, ~out)[:, 0]
        )[out]

    misses = {name: value - truth for name, value in says.items()}
    bloom = np.isin(month, CONFIG["bloom"])
    metrics = score(misses, dict(all=truth == truth, bloom=bloom, rest=~bloom), split)
    metrics |= judge(metrics, CONFIG, len(CONFIG["periods"]))
    metrics |= {f"{name}.all.bias": float(miss.mean()) for name, miss in misses.items()}
    metrics |= {
        f"{name}.follows": float(np.corrcoef(value, truth)[0, 1])
        for name, value in says.items()
    }
    metrics |= dict(
        profiles=float(len(truth)),
        read_middle=float(np.exp(np.median(truth))),
        model_middle=float(np.exp(np.median(says["model"]))),
    )
    curves = [
        dict(
            name=f"{time:%d %B %Y}",
            read=round(float(np.exp(truth[k])), 1),
            says={
                name: round(float(np.exp(value[k])), 1) for name, value in says.items()
            },
        )
        for k, time in enumerate(table.time)
    ]
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
