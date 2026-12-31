"""Tutorial 22.3: forecasts of the next seven days, each from a fit to the days before it: every week of the hidden months, and at some moments of the year. Writes `fits/forecast.json`.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:fit_forecast
"""

import json

import numpy as np
from etas import (
    CONFIG as SHARED,
    HERE,
    SMALLEST,
    WINDOW,
    all_quakes,
    days_since,
    described,
    filled,
    fitted,
    make,
    slope_of_sizes,
    to_km,
)
from quakes import DAYS, SEEN

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AHEAD = CONFIG["days"]
EDGES = [np.arange(low, high + 1, CONFIG["cell"]) for low, high in WINDOW]
TOWNS = {k: to_km(*v) for k, v in CONFIG["towns"].items()}


def on_map(place):
    return np.histogram2d(*place.T, EDGES)[0]


def in_best(score, came):
    """How many of the quakes fall into the cells with the highest score. Cells that tie share."""
    score, came = score.ravel(), came.ravel()
    order = np.argsort(-score, kind="stable")[: CONFIG["best"]]
    last = score[order[-1]]
    sure, tied = score > last, score == last
    left = CONFIG["best"] - sure.sum()
    return float(came[sure].sum() + came[tied].sum() * left / tied.sum())


def forecast(day, seed, year=False):
    """What the quakes before a day say about the next seven days, and what came. `year` takes the numbers of the whole year instead of a fit to the days before."""
    quakes, rng = all_quakes(), np.random.default_rng([CONFIG["seed"], seed])
    before = quakes.those(quakes.time < day)
    came = quakes.those((quakes.time >= day) & (quakes.time < day + AHEAD))
    q = fitted("etas", filled(quakes, 0.0, DAYS if year else day))
    beta = slope_of_sizes(before.size)
    many, strong, total = [], [], np.zeros([len(e) - 1 for e in EDGES])
    near = {k: 0 for k in TOWNS}
    away = 0
    for _ in range(CONFIG["futures"]):
        try:
            made = make("etas", q, beta, before, day, day + AHEAD, rng)
        except OverflowError:
            # it counts as a week with the most quakes and a strong one, but it has no map
            away += 1
            many.append(SHARED["most"])
            strong.append([True] * len(CONFIG["strong"]))
            continue
        many.append(len(made.time))
        strong.append([(made.size >= m - SMALLEST).any() for m in CONFIG["strong"]])
        total += on_map(made.place)
        large = made.place[made.size >= CONFIG["strong"][0] - SMALLEST]
        for town, spot in TOWNS.items():
            near[town] += bool(
                (np.hypot(*(large - spot).T) < CONFIG["near"]).any()
            )
    kept = len(many) - away
    expected, seen = total / kept, on_map(came.place)
    older = on_map(before.place)
    week = on_map(before.place[before.time >= day - AHEAD])
    return dict(
        day=float(day),
        range=np.quantile(many, SHARED["range"]).tolist(),
        mean=float(np.mean(many)),
        came=len(came.time),
        strong=np.mean(strong, axis=0).tolist(),
        strong_came=[bool((came.size >= m - SMALLEST).any()) for m in CONFIG["strong"]],
        towns={k: v / kept for k, v in near.items()},
        best=dict(
            etas=in_best(expected, seen),
            all=in_best(older, seen),
            week=in_best(week + older / (older.sum() + 1), seen),
        ),
        ran_away=away,
        numbers=described("etas", q),
        map=np.round(expected, 4).tolist(),
        quakes=np.round(came.place, 1).tolist(),
        sizes=np.round(came.size + SMALLEST, 1).tolist(),
    )


if __name__ == "__main__":
    weeks = np.arange(SEEN, DAYS - AHEAD + 1e-9, AHEAD)
    moments = [days_since(m) for m in CONFIG["moments"]]
    days = [*weeks.tolist(), *moments]
    tasks = [(d, i) for i, d in enumerate(days)]
    tasks += [(d, i, True) for d, i in tasks[len(weeks) :]]
    found = run_jobs(forecast, tasks, cores=CONFIG["cores"])
    weekly, rest = found[: len(weeks)], found[len(weeks) :]
    shown, borrowed = rest[: len(moments)], rest[len(moments) :]
    for row in weekly:
        for key in ("map", "quakes", "sizes", "towns", "numbers"):
            del row[key]
    came = np.array([r["came"] for r in weekly])
    low, _, high = np.array([r["range"] for r in weekly]).T
    counted = came.sum()
    out = dict(
        weeks=weekly,
        inside=int(((came >= low) & (came <= high)).sum()),
        caught={k: sum(r["best"][k] for r in weekly) / counted for k in ("etas", "all", "week")},
        strong=dict(
            expected=np.sum([r["strong"] for r in weekly], axis=0).tolist(),
            came=np.sum([r["strong_came"] for r in weekly], axis=0).tolist(),
        ),
        cells=int(np.prod([len(e) - 1 for e in EDGES])),
        moments=[
            dict(when=when, year=dict(range=b["range"], strong=b["strong"]), **row)
            for when, row, b in zip(CONFIG["moments"], shown, borrowed, strict=True)
        ],
    )
    (HERE / "fits/forecast.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("weeks", "moments")})
    for r in found:
        print({k: v for k, v in r.items() if k not in ("map", "quakes", "sizes")})
