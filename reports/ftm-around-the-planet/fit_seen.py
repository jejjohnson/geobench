"""The numbers of tutorial 32.5: the model as a satellite, a station and a plane see
it."""

import numpy as np
import pandas as pd
from air import AREA, HERE, ROWS, load
from burn import MONTHS, monthly
from planet import box_of, column, floor_of, landed, save

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def onto(x, mass, rungs=12):
    """A profile on layers of equal weight, the top first   (rungs, ...)."""
    x, mass = x[::-1], mass[::-1]
    total = np.concatenate([0 * mass[:1], np.cumsum(mass, 0)])
    gas = np.concatenate([0 * mass[:1], np.cumsum(x * mass, 0)])
    out = np.empty((rungs, x.shape[1]))
    for i in range(x.shape[1]):
        walls = np.linspace(0, total[-1, i], rungs + 1)
        out[:, i] = np.diff(np.interp(walls, total[:, i], gas[:, i])) / np.diff(walls)
    return out


def satellite(days, mass):
    """Each box and day that the satellite saw: what it says, and what it would say of
    the model's air, with its kernel and without."""
    file = np.load(HERE / "data/satellite.npz")
    # an orbit that began on the last day of the year before counts as day -1
    keep = (file["count"] >= CONFIG["fewest"]) & (file["day"] >= 0)
    day, box = file["day"][keep].astype(int), file["box"][keep].astype(int)
    kernel, guess, weight = (
        file[k][keep].astype(float).T for k in ("kernel", "guess", "weight")
    )
    weight = weight / weight.sum(0)
    row, place = box // 72, box % 72
    light = np.full((12, len(day)), np.nan)
    for d in range(365):
        here = np.flatnonzero(day == d)
        x = days[d][:, row[here], place[here]].astype(float)
        light[:, here] = onto(x, mass[d][:, row[here], place[here]])
    top = np.where(np.arange(12)[:, None] < CONFIG["top"], guess, light)
    return dict(
        day=day,
        row=row,
        place=place,
        said=file["blended"][keep].astype(float),
        count=file["count"][keep],
        kernel=kernel,
        guess=guess,
        plain=(weight * light).sum(0),
        smooth=(weight * (guess + kernel * (light - guess))).sum(0),
        # the same, with the satellite's own guess for the top of the column
        swapped=(weight * (guess + kernel * (top - guess))).sum(0),
        swapped_plain=(weight * top).sum(0),
        profile=light,
    )


def by(key, value, size, weight=None):
    """Means of the values that share a key; nothing where there's none."""
    weight = np.ones(len(key)) if weight is None else weight
    n = np.bincount(key, weight, size)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, np.bincount(key, weight * value, size) / n, np.nan)


def planes(means, tall, mass):
    """HIPPO's flasks against the model's air of the same month: each flight series less
    its own mean, by latitude and height."""
    table = pd.read_csv(HERE / "data/plane.csv").dropna()
    top = CONFIG["rungs"][-1] * 1e3
    table = table[(table.high < top) & (table.value > CONFIG["lowest"])]
    month = ((table.year % 1) * 12).astype(int).to_numpy()
    flight = np.searchsorted(CONFIG["flights"], table.year.to_numpy())
    says = np.array(
        [
            means[(m, *floor_of(s.lat, s.lon, s.high, tall, mass))]
            for m, s in zip(month, table.itertuples(), strict=True)
        ]
    )
    seen = table.value.to_numpy()
    less = lambda v: v - by(flight, v, flight.max() + 1)[flight]
    seen, says = less(seen), less(says)
    lat = np.digitize(table.lat, CONFIG["belts"][1:-1])
    high = np.digitize(table.high, np.array(CONFIG["rungs"][1:-1]) * 1e3)
    cell = lat * (len(CONFIG["rungs"]) - 1) + high
    size = (len(CONFIG["belts"]) - 1) * (len(CONFIG["rungs"]) - 1)
    grid = lambda v: by(cell, v, size).reshape(len(CONFIG["belts"]) - 1, -1)
    return dict(
        seen=grid(seen),
        says=grid(says),
        count=np.bincount(cell, minlength=size).reshape(len(CONFIG["belts"]) - 1, -1),
        alike=float(np.corrcoef(seen, says)[0, 1]),
        miss=rms(seen - says),
        size=rms(seen),
        flights=int(flight.max() + 1),
        flasks=len(seen),
        # without the heights: every flask as if it were taken on the ground
        belts=CONFIG["belts"],
        rungs=CONFIG["rungs"],
    )


def spots(table):
    """How far some boxes stand out of the mean of the eight around them."""
    out = {}
    for name, place in CONFIG["spots"].items():
        row, column = box_of(*place)
        around = table[row - 1 : row + 2, np.arange(column - 1, column + 2) % 72]
        ring = np.delete(around.ravel(), 4)
        out[name] = table[row, column] - np.nanmean(ring)
    return out


def stations(means, tall, mass):
    """The mean of a year at each station, in the right layer and on the ground."""
    table = landed("ch4", CONFIG["years"])
    out = []
    for site, here in table.groupby(level=0):
        if len(here) < CONFIG["months"]:
            continue
        lat, lon, high = here[["lat", "lon", "high"]].iloc[0]
        layer, row, place = floor_of(lat, lon, high, tall, mass)
        month = here["month"].to_numpy() - 1
        out.append(
            dict(
                site=site,
                lat=lat,
                lon=lon,
                high=high,
                layer=layer,
                seen=here["value"].mean(),
                right=means[month, layer, row, place].mean(),
                floor=means[month, 0, row, place].mean(),
            )
        )
    return out


def main():
    mass = load(mended=False).mass[:-1]
    run = np.load(HERE / "fits/whole.npz")
    days, means = run["days"], run["means"][:, 0].astype(float)
    tall = np.load(HERE / "data/winds.npz")["high"].astype(float).mean(0)
    s = satellite(days, mass)
    off = s["said"] - s["smooth"]
    shift = np.average(off, weights=AREA[s["row"], s["place"]])
    other = s["said"] - s["swapped"]
    other = other - np.average(other, weights=AREA[s["row"], s["place"]])
    month = MONTHS[s["day"]]
    row_month = month * 46 + s["row"]
    box = s["row"] * 72 + s["place"]
    size = 12 * 46
    table = lambda v: by(row_month, v, size).reshape(12, 46)

    # a month with all its days against the days that were seen
    whole = np.array([column(days[d], mass[d]) for d in range(365)])
    every = monthly(whole)
    cell = month * 3312 + box
    got = by(cell, whole[s["day"], s["row"], s["place"]], 12 * 3312).reshape(12, 46, 72)
    gap = got - every
    save(
        "seen",
        dict(
            lat=ROWS,
            kernel={
                k: dict(
                    kernel=s["kernel"][:, w].mean(1),
                    guess=s["guess"][:, w].mean(1),
                    model=s["profile"][:, w].mean(1),
                    plain=s["plain"][w].mean(),
                    smooth=s["smooth"][w].mean(),
                )
                for k, (a, b) in CONFIG["kernels"].items()
                for w in [(ROWS[s["row"]] >= a) & (ROWS[s["row"]] < b)]
            },
            cost=dict(
                by_row=by(s["row"], s["plain"] - s["smooth"], 46),
                table=table(s["plain"] - s["smooth"]),
                by_row_swapped=by(s["row"], s["swapped_plain"] - s["swapped"], 46),
                rms=float(np.std(s["plain"] - s["smooth"])),
                mean_swapped=float(np.mean(s["swapped_plain"] - s["swapped"])),
                mean=float(np.mean(s["plain"] - s["smooth"])),
            ),
            looks=np.bincount(cell, minlength=12 * 3312).reshape(12, 46, 72),
            share=float(len(np.unique(box)) / 3312),
            sampling=dict(
                gap=gap[[0, 6]],
                rms=float(np.sqrt(np.nanmean(gap**2))),
                big=float(np.nanquantile(np.abs(gap), 0.95)),
            ),
            against=dict(
                shift=float(shift),
                said=by(box, s["said"], 3312).reshape(46, 72),
                says=by(box, s["smooth"] + shift, 3312).reshape(46, 72),
                by_row=by(s["row"], off - shift, 46),
                table=table(off - shift),
                alike=float(np.corrcoef(s["said"], s["smooth"])[0, 1]),
                by_row_swapped=by(s["row"], other, 46),
                rms=float(np.std(off)),
                rms_swapped=float(np.std(other)),
                rms_plain=float(np.std(s["said"] - s["plain"])),
                spread=float(np.std(s["said"])),
                pixels=int(s["count"].sum()),
                rows=len(off),
            ),
            stations=stations(means, tall, mass.mean(0)),
            planes=planes(means, tall, mass.mean(0)),
            spots={
                k: spots(by(box, s[k], 3312).reshape(46, 72))
                for k in ("said", "smooth")
            },
        ),
    )


if __name__ == "__main__":
    main()
