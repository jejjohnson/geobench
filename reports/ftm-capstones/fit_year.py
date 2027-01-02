"""The numbers of tutorial 35.2: one well, a year, and the gas that it let go."""

import json

import numpy as np
from chain import Winds
from opened import HERE, REPORTS, save
from year import ASSUMED, CONFIG as YEAR, DAYS, NAMES, Law, number, quiet, readers, table

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CRAFTS = ("S2A", "S2B", "L8")


def era():
    bars = json.loads((REPORTS / "ftm-near-ground/fits/winds.json").read_text())["bars"]
    return Winds(bars["era"]["rule"])


def span(v, parts=(0.05, 0.5, 0.95)):
    return np.quantile(v, parts)


def kind(craft):
    return "L8" if craft == "L8" else "S2"


def shared(rng, count):
    """The factor that every look of a draw has in common."""
    return np.exp(sum(s * rng.standard_normal(count) for s in CONFIG["shared"].values()))


def by_hand(rows, read, days=len(DAYS)):
    """Three sums that need no chain   [kt]: the plumes' mean rate all year; zeros for the
    clear looks without one; and each plume over the chance to see it."""
    line = CONFIG["line"]
    rate, seen = [], []
    for r in rows:
        reader, hit = read[kind(r["craft"])], r["reading"] > line * r["noise"]
        leak = float(reader.invert(r["reading"], r["noise"])) if hit else 0.0
        rate.append(leak * r["wind"] / ASSUMED)
        seen.append(float(reader.seen(max(leak, 1e-3), r["noise"], line)) if hit else 1.0)
    rate, seen = np.array(rate), np.array(seen)
    hours, hit = days * 24 / 1000, rate > 0
    s, off = rate[hit].std() / rate[hit].mean(), CONFIG["one"]
    share = (hit / seen).sum() / len(rate)
    return dict(
        plumes=float(rate[hit].mean() * hours),
        zeros=float(rate.mean() * hours),
        over_chance=float((rate / seen).mean() * hours),
        error=float(np.sqrt(((1 + s**2) * (1 + off**2) / min(share, 1) - 1) / len(rate))),
        looks=len(rate),
        seen=int(hit.sum()),
        rate=rate,
        chance=seen,
    )


def one_exam(k):
    """A made-up year with the same looks: how the true mass lies among the draws."""
    rng = np.random.default_rng([CONFIG["seed"], 1, k])
    read, hrs, rows = readers(), era(), usable()
    law = Law(rows, read, hrs, quiet(), rng, 8)
    truth = law.rates[0]
    made = []
    for r in rows:
        wind = hrs.draw(r["wind"], 1, rng)[0]
        leak = truth[number(r["day"])] * ASSUMED / max(wind, YEAR["calm"])
        made.append(r | dict(reading=float(read[kind(r["craft"])].draw(leak, r["noise"], rng))))
    got = Law(made, read, hrs, quiet(), rng)
    mass = truth.sum() * 24 / 1000
    return dict(number=k, truth=mass, rank=float((got.mass < mass).mean()), got=span(got.mass).tolist())


def few(looks, k):
    """The same year from a few of its looks, spread at random."""
    rng = np.random.default_rng([CONFIG["seed"], 2, looks, k])
    rows, read = usable(), readers()
    some = [rows[i] for i in np.sort(rng.choice(len(rows), looks, replace=False))]
    hand = by_hand(some, read)
    got = Law(some, read, era(), quiet(), rng)
    return dict(looks=looks, got=span(got.mass).tolist(), hand=hand["over_chance"], error=hand["error"])


def usable():
    """The looks that count: clear ones, on days whose answer isn't given."""
    known = quiet()
    return [r for r in table() if r["usable"] and not known[number(r["day"])]]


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
            dict(day=r["day"], reading=r["reading"], made=span(made), rank=float(np.mean(made < r["reading"])))
        )
    ranks = np.array([g["rank"] for g in got])
    return dict(rows=got, holds=[float(np.mean(np.abs(ranks - 0.5) < v / 2)) for v in CONFIG["levels"]])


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
    law = Law(rows, read, hrs, known, rng)
    factor = shared(rng, YEAR["draws"])
    open_end = known.copy()
    open_end[number(YEAR["stopped"]) :] = False
    late = [r for r in table() if r["usable"] and not open_end[number(r["day"])]]
    exams = run_jobs(one_exam, [(k,) for k in range(CONFIG["exam"])])
    rule = CONFIG["few"]
    thin = run_jobs(few, [(n, k) for n in rule["looks"] for k in range(rule["times"])])
    ranks = np.array([e["rank"] for e in exams])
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
                band=span(law.rates, (0.05, 0.5, 0.95)),
                on=(law.rates > 0).mean(0),
                growing=span(np.cumsum(law.rates, 1) * 0.024),
            ),
            crafts={c: describe(Law([r for r in rows if r["craft"] == c], read, hrs, known, rng), factor) for c in CRAFTS},
            without_end=describe(Law(late, read, hrs, open_end, rng), factor),
            hand=by_hand(rows, read),
            forecast={c: forecast(rows, c, read, hrs, known, rng) for c in CRAFTS},
            exam=dict(rows=exams, levels=CONFIG["levels"], holds=[float(np.mean(np.abs(ranks - 0.5) < v / 2)) for v in CONFIG["levels"]]),
            few=thin,
            shared=float(np.sqrt(sum(s**2 for s in CONFIG["shared"].values()))),
        ),
    )
