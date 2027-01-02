"""The numbers of tutorial 35.2: one well, a year, and the gas that it let go."""

import json

import numpy as np
from chain import Winds
from shelf import REPORTS, save
from year import (
    ASSUMED,
    CONFIG as YEAR,
    DAYS,
    NAMES,
    Law,
    bare,
    era5,
    number,
    quiet,
    readers,
    table,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CRAFTS = ("S2A", "S2B", "L8")


def era():
    bars = json.loads((REPORTS / "ftm-near-ground/fits/winds.json").read_text())["bars"]
    return Winds(bars["era"]["rule"])


def span(v, parts=(0.05, 0.5, 0.95)):
    """The 90 % range and the middle of the draws, which are the first axis."""
    return np.quantile(v, parts, axis=0)


def kind(craft):
    return "L8" if craft == "L8" else "S2"


def shared(rng, count):
    """The factor that every look of a draw has in common."""
    return np.exp(
        sum(s * rng.standard_normal(count) for s in CONFIG["shared"].values())
    )


def by_hand(rows, read):
    """Three sums that need no chain   [kt]: the plumes' mean rate all year; zeros for the
    clear looks without one; and each plume over the chance to see it. A clear look on a
    day that is known to be quiet is a zero too."""
    line, known = CONFIG["line"], quiet()
    rate, seen = [], []
    for r in rows:
        reader = read[kind(r["craft"])]
        hit = r["reading"] > line * r["noise"] and not known[number(r["day"])]
        leak = float(reader.invert(r["reading"], r["noise"])) if hit else 0.0
        rate.append(leak * r["wind"] / ASSUMED)
        seen.append(
            float(reader.seen(max(leak, 1e-3), r["noise"], line)) if hit else 1.0
        )
    rate, seen = np.array(rate), np.array(seen)
    hours, hit = len(DAYS) * 24 / 1000, rate > 0
    each = rate / seen
    return dict(
        plumes=float(rate[hit].mean() * hours),
        zeros=float(rate.mean() * hours),
        over_chance=float(each.mean() * hours),
        error=float(each.std(ddof=1) / each.mean() / np.sqrt(len(each))),
        looks=len(rate),
        seen=int(hit.sum()),
        rate=rate,
        chance=seen,
    )


def clear():
    return [r for r in table() if r["usable"]]


def asked(rows, known):
    """The looks on days whose answer isn't given."""
    return [r for r in rows if not known[number(r["day"])]]


def usable():
    return asked(clear(), quiet())


def mast():
    """ERA5's wind above the well and the airport's, 27 km away, in the hour of the passes
    and in all hours: both means, and how far one is from the other   [m/s]."""
    air = era5()
    at = [np.abs(air["airport_when"] - h).argmin() for h in air["hour"]]
    gap = np.abs(air["airport_when"][at] - air["hour"])
    said, real = np.hypot(air["east"], air["north"]), air["airport_wind"][at]
    near = gap <= np.timedelta64(30, "m")
    passes = near & (np.arange(len(said)) % 24 == YEAR["hour"])
    return {
        name: dict(
            era5=float(said[m].mean()),
            mast=float(real[m].mean()),
            off=float(np.sqrt(np.mean((said[m] - real[m]) ** 2))),
            hours=int(m.sum()),
        )
        for name, m in dict(passes=passes, all=near).items()
    }


def forecast(rows, out, read, hrs, known, rng):
    """What the other satellites say that one of them should read, before it is asked."""
    law = Law([r for r in rows if r["craft"] != out], read, hrs, known, rng)
    got = []
    for r in rows:
        if r["craft"] != out:
            continue
        rate = law.rates[:, number(r["day"])]
        wind = hrs.draw(r["wind"], len(rate), rng)
        leak = rate * ASSUMED / np.maximum(wind, YEAR["calm"])
        made = read[kind(out)].draw(leak, r["noise"], rng)
        got.append(
            dict(
                day=r["day"],
                reading=r["reading"],
                made=span(made),
                rank=float(np.mean(made < r["reading"])),
            )
        )
    ranks = np.array([g["rank"] for g in got])
    pairs = np.log([[g["made"][1], g["reading"]] for g in got])
    return dict(
        rows=got,
        skill=float(np.corrcoef(pairs.T)[0, 1]),
        holds=[float(np.mean(np.abs(ranks - 0.5) < v / 2)) for v in CONFIG["levels"]],
    )


def describe(law, factor):
    return dict(
        mass=span(law.mass * factor),
        alone=span(law.mass),
        share=span(law.on),
        rate=span(law.rates.sum(1) / (law.rates > 0).sum(1)),
        worth=law.worth,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    read, hrs, known, rows = readers(), era(), quiet(), usable()
    late_rng = np.random.default_rng([CONFIG["seed"], 1])
    law = Law(rows, read, hrs, known, rng)
    factor = shared(rng, YEAR["draws"])
    open_end = known.copy()
    open_end[number(YEAR["stopped"]) :] = False
    taught = [number(day) for day in bare()]
    late = [r for r in asked(clear(), open_end) if number(r["day"]) not in taught]
    save(
        "year",
        dict(
            days=[str(d) for d in DAYS],
            looks=table(),
            counted=len(rows),
            known=known,
            law=describe(law, factor)
            | dict(
                chain={n: span(np.exp(v)) for n, v in zip(NAMES, law.h.T, strict=True)},
                band=span(law.rates),
                on=(law.rates > 0).mean(0),
                growing=span(np.cumsum(law.rates, 1) * 0.024),
            ),
            crafts={
                c: describe(
                    Law([r for r in rows if r["craft"] == c], read, hrs, known, rng),
                    factor,
                )
                for c in CRAFTS
            },
            without_end=describe(Law(late, read, hrs, open_end, rng), factor),
            hand=by_hand(clear(), read),
            mast=mast(),
            # the same year if the wind of ERA5 were the real one
            believed=describe(
                Law(rows, read, Winds(CONFIG["believed"]), known, late_rng), factor
            ),
            forecast={c: forecast(rows, c, read, hrs, known, rng) for c in CRAFTS},
            shared=float(np.sqrt(sum(s**2 for s in CONFIG["shared"].values()))),
        ),
    )
