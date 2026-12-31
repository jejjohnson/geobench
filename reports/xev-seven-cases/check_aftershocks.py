"""Tutorial 24.5: are the forecasts honest? Made sequences whose first hours are read as a network sees them, and whose next seven days are known. And the real forecasts of the simple law and of the large model side by side. Writes `fits/aftershock_checks.json`."""

import numpy as np
from aftershocks import (
    AHEAD,
    CONFIG as SHARED,
    COUNTED,
    MISSED,
    SMALLEST,
    Record,
    borrowed,
    edge,
    filled,
    fitted,
    futures,
    make,
    numbers,
    score,
)
from cases import read, save
from fit_law import CONFIG as LAW, told, updated

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = (*SHARED["ways"]["fitted"], "law")


def compared(ends, count, came, rng):
    """The range of a forecast, and the share of its futures with fewer quakes than came. Ties are split by chance."""
    return dict(
        range=[float(v) for v in ends],
        below=float((count < came).mean() + rng.random() * (count == came).mean()),
    )


def of_a_kind(seed, belief):
    """A made sequence: its first hours are read as a network sees them, then its next seven days are forecast."""
    rng = np.random.default_rng([CONFIG["seed"], seed])
    shock = Record(np.zeros(1), np.array([CONFIG["shock"] - SMALLEST]))
    while True:
        q = rng.multivariate_normal(*belief)
        v = numbers(q, np)
        first = make(v, shock, 0.0, CONFIG["read"], rng)
        if first is None or len(first.time) > CONFIG["most"]:
            continue
        full = Record(*(np.concatenate(v) for v in zip(shock, first, strict=True)))
        m = np.asarray(edge(v, filled(full, CONFIG["read"]), full.time))
        shown = full.size > m + MISSED["soft"] * rng.standard_normal(len(m))
        shown[0] = True
        seen = Record(full.time[shown], full.size[shown])
        if len(seen.time) >= CONFIG["least"]:
            break
    start, end = CONFIG["read"], CONFIG["read"] + AHEAD
    after = make(v, full, start, end, rng)
    most = SHARED["most_counted"]
    came = most if after is None else min(int((after.size >= COUNTED).sum()), most)
    out = dict(read=len(seen.time), missed=int((~shown).sum()), came=came)
    data = filled(seen, start)
    for way in SHARED["ways"]["fitted"]:
        ends = way not in SHARED["ways"]["endless"]
        draws, _ = fitted(way, belief, data, (CONFIG["seed"], seed))
        count, _ = futures(draws, seen, start, end, CONFIG["futures"], rng, ends)
        out[way] = compared(np.quantile(count, SHARED["range"], method="nearest"), count, came, rng)
    late = seen.between(LAW["since"] / 24, start)
    draws, _ = updated(CONFIG["shock"], late.time, late.size, start, rng)
    law = told(draws, CONFIG["shock"], start, rng)
    out["law"] = compared(law["range"], law["count"], came, rng)
    return out


if __name__ == "__main__":
    middle, spread, _ = borrowed(np.random.default_rng(CONFIG["seed"]))
    tasks = [(i, (middle, spread)) for i in range(CONFIG["records"])]
    made = run_jobs(of_a_kind, tasks, **CONFIG["jobs"])
    # the real forecasts that both models made
    law = {(r["shock"], r["hours"]): r for r in read("law")["moments"]}
    real = [
        r | {"law": law[r["shock"], r["hours"]]["law"]}
        for r in read("aftershocks")["moments"]
        if (r["shock"], r["hours"]) in law
    ]
    low, _, high = SHARED["range"]
    quiet = [r for r in real if r["shock"] != "Visso"]
    ways = ("borrowed", *WAYS, "year")
    save(
        "aftershock_checks",
        real={w: score(real, w) for w in ways},
        without_visso={w: score(quiet, w) for w in ways},
        many=[len(real), len(quiet)],
        made=made,
        score={w: score(made, w) for w in WAYS},
        inside={w: float(np.mean([low < r[w]["below"] < high for r in made])) for w in WAYS},
    )
