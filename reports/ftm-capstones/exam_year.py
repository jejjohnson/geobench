"""The tests of 35.2's chain of days: made-up years whose gas is known, and the real year
with only some of its looks."""

import numpy as np
from fit_year import asked, by_hand, clear, era, kind, span, usable
from shelf import save
from year import ASSUMED, CONFIG as YEAR, Law, number, quiet, readers

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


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
        made.append(
            r | dict(reading=float(read[kind(r["craft"])].draw(leak, r["noise"], rng)))
        )
    got = Law(made, read, hrs, quiet(), rng)
    mass = truth.sum() * 24 / 1000
    return dict(
        number=k,
        truth=mass,
        rank=float((got.mass < mass).mean()),
        got=span(got.mass).tolist(),
    )


def few(looks, k):
    """The same year from a few of its looks, spread at random."""
    rng = np.random.default_rng([CONFIG["seed"], 2, looks, k])
    rows, read = clear(), readers()
    some = [rows[i] for i in np.sort(rng.choice(len(rows), looks, replace=False))]
    hand = by_hand(some, read)
    got = Law(asked(some, quiet()), read, era(), quiet(), rng)
    return dict(
        looks=looks,
        got=span(got.mass).tolist(),
        hand=hand["over_chance"],
        error=hand["error"],
    )


if __name__ == "__main__":
    exams = run_jobs(one_exam, [(k,) for k in range(CONFIG["exam"])])
    rule = CONFIG["few"]
    thin = run_jobs(few, [(n, k) for n in rule["looks"] for k in range(rule["times"])])
    ranks = np.array([e["rank"] for e in exams])
    holds = [float(np.mean(np.abs(ranks - 0.5) < v / 2)) for v in CONFIG["levels"]]
    exam = dict(rows=exams, levels=CONFIG["levels"], holds=holds, rank=ranks.mean())
    save("year_exam", dict(exam=exam, few=thin))
