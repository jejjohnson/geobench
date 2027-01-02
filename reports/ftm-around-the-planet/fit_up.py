"""The numbers of tutorial 32.2: how gas climbs, how it crosses the equator, and how old
the air is up high."""

import jax.numpy as jnp
import numpy as np
import pandas as pd
from air import AREA, DAY, HERE, ROWS, carry, day_of, load
from planet import PPT, box_of, floor_of, landed, landing, maps, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = {
    "all": {},
    "no_storms": dict(with_storms=False),
    "no_stirring": dict(with_stirring=False),
    "winds_only": dict(with_storms=False, with_stirring=False),
}


def climb(air, high):
    """Gas that is let out on the first day of a month, and the heights it gets to."""
    places = list(CONFIG["places"].values())
    first = jnp.asarray(np.stack([landing(*p) for p in places]), jnp.float32)
    first = first[:, None] * (jnp.arange(29) < 1)[:, None, None]
    edges = np.array(CONFIG["bands"]) * 1e3
    out = {}
    for month, start in CONFIG["starts"].items():
        out[month] = {}
        for way, options in WAYS.items():
            x, bands = 0 * first, []
            for d in range(start, start + CONFIG["days"]):
                more = first if d == start else 0 * first
                x, _ = carry(x, day_of(air, d, jnp.float32), more, 0 * x, **options)
                gas = np.asarray(x, float) * air.mass[d + 1]
                # how much of each layer lies between two heights
                low, top = high[d, :-1, None], high[d, 1:, None]
                inside = np.minimum(top, edges[1:, None, None]) - np.maximum(
                    low, edges[:-1, None, None]
                )
                share = np.clip(inside / (top - low), 0, 1)
                each = (gas[:, :, None] * share).sum((1, 3, 4))
                bands.append(each / each.sum(-1, keepdims=True))
            out[month][way] = np.array(bands).transpose(1, 0, 2)  # place, day, band
    return out


def towers(air, high):
    """How much air the storms lift through about five kilometres   [kg/m2/day]."""
    level = np.abs(high[:, 1:-1].mean((0, 2, 3)) - CONFIG["tower"] * 1e3).argmin()
    lifted = air.lifted[:, level] / AREA * DAY
    days = np.arange(365)
    season = lambda a, b: lifted[(days >= a) & (days < b)].mean(0)
    return dict(
        **{k: season(a, a + 31) for k, a in CONFIG["starts"].items()},
        year=lifted.mean(0),
        column=float(air.mass[:-1].sum(1).mean((0,)).sum() / AREA.sum()),
    )


def heavy(air, tall):
    """Sulphur hexafluoride on the ground by latitude, and the time in which the halves
    mix; and what five stations read   [parts per trillion, years]."""
    table = landed("sf6", (CONFIG["year"], CONFIG["year"]))
    seen = table.groupby(level=0)[["lat", "lon", "high", "value"]].mean()
    mass = air.mass[:-1].mean(0)
    north = (ROWS > 0)[:, None] * np.ones(72)
    half = lambda x, w: (x * mass * w).sum() / (mass * w).sum()
    source = maps("sf6")[0]
    share = (source * north).sum() / source.sum()
    growth = CONFIG["heavy"] * 1e6 * PPT / mass.sum()  # of the whole air, in a year
    out = {}
    for name in ("heavy", "heavy_no_storms", "heavy_no_stirring"):
        mean = np.load(HERE / f"fits/{name}.npz")["means"].mean(0)[0].astype(float)
        gap = half(mean, north) - half(mean, 1 - north)
        ground = [
            (mean[0] * AREA * w).sum() / (AREA * w).sum() for w in (north, 1 - north)
        ]
        out[name] = dict(
            zonal=mean[0].mean(-1),
            stations=[
                mean[floor_of(s.lat, s.lon, s.high, tall, mass)]
                for s in seen.itertuples()
            ],
            gap=gap,
            ground=ground[0] - ground[1],
            # d(N - S)/dt = 0 = 2 (2 share - 1) growth - 2 (N - S) / time
            time=gap / ((2 * share - 1) * growth),
            # the same with what the ground says, as the two boxes of 31.2 do
            time_ground=(ground[0] - ground[1]) / ((2 * share - 1) * growth),
        )
    return dict(
        ways=out,
        share=share,
        growth=growth,
        site=list(seen.index),
        seen={k: seen[k].to_numpy() for k in seen},
    )


def ages(high):
    """How old the air is, by latitude and height, and what was found there."""
    file = np.load(HERE / "fits/clock.npz")
    age = file["means"].mean(0)[0].mean(-1)  # years, (layer, row)
    middle = (high[:, 1:] + high[:, :-1]).mean(0).mean(-1) / 2e3  # km
    rungs = np.arange(0, 41.0)
    grid = np.array([np.interp(rungs, middle[:, r], age[:, r]) for r in range(46)]).T
    seen = pd.read_csv(HERE / "data/age.csv")
    seen = seen[(seen["count"] >= CONFIG["fewest"]) | (seen.kind == "balloon")]
    keep = seen[(seen.gas == "SF6_corr") & (seen.high <= CONFIG["highest"])]
    at = [
        np.interp(k.high, middle[:, r], age[:, r])
        for k in keep.itertuples()
        for r in [box_of(k.lat, 0)[0]]
    ]
    return dict(
        high=rungs,
        age=grid,
        drift=np.diff(file["years"][:, 0])[-3:],
        seen={k: keep[k].to_numpy() for k in ("kind", "lat", "high", "years")},
        model=np.array(at),
    )


def main():
    air = load()
    high = np.load(HERE / "data/winds.npz")["high"].astype(float)
    save(
        "up",
        dict(
            days=CONFIG["days"],
            bands=CONFIG["bands"],
            places=CONFIG["places"],
            climb=climb(air, high),
            towers=towers(air, high),
            lat=ROWS,
            heavy=heavy(air, high.mean(0)),
            ages=ages(high),
        ),
    )


if __name__ == "__main__":
    main()
