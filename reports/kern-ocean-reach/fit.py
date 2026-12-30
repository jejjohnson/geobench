"""The numbers of the page on how to choose a length."""

import json
import sys

import numpy as np
from reach import (
    HERE,
    NAMES,
    area,
    between,
    crowded,
    of_distance,
    off,
    points,
    readings,
    rules,
    scores,
)

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-world-map"))
from globe import TEST  # noqa: E402


CONFIG = read_settings(__file__)


LENGTHS = np.round(np.geomspace(*CONFIG["lengths"]), 4)  # 1,000 km
STRETCHES = CONFIG["stretches"]


def study(name, sets, stretch=1.0, lengths=LENGTHS):
    """Error of the map and scores for each length, and what each way of choosing gets. One set of readings for each December."""
    wrong, told, picks = [], [], []
    for places, warmer, seen, y in sets:
        rest = np.setdiff1d(np.arange(len(places)), seen)[::7]
        X, new, w = (
            points(places[seen], stretch),
            points(places[rest], stretch),
            area(places[rest]),
        )
        D, across = between(X, X), between(new, X)

        def error(ell):
            score, alpha = scores(of_distance(name, D, ell), y)
            return off(
                y.mean() + of_distance(name, across, ell) @ alpha, warmer[rest], w
            ), score

        e, s = zip(*(error(ell) for ell in lengths))
        wrong.append(e)
        told.append(s)
        chosen = {
            **rules(X),
            "align": lengths[np.argmax([v["align"] for v in s])],
            "centred": lengths[np.argmax([v["centred"] for v in s])],
            "left_out": lengths[np.argmin([v["left_out"] for v in s])],
            "truth": lengths[np.argmin(e)],
        }
        picks.append({k: (float(v), error(v)[0]) for k, v in chosen.items()})
    ways = {
        k: dict(
            ell=float(np.median([p[k][0] for p in picks])),
            low=min(p[k][0] for p in picks),
            high=max(p[k][0] for p in picks),
            error=float(np.mean([p[k][1] for p in picks])),
        )
        for k in picks[0]
    }
    mean = {
        k: np.mean([[v[k] for v in s] for s in told], 0).tolist() for k in told[0][0]
    }
    return dict(error=np.mean(wrong, 0).tolist(), **mean, ways=ways)


if __name__ == "__main__":
    said = dict(
        lengths=LENGTHS.tolist(),
        counts=(100, 300, 1000),
        stretches=STRETCHES,
        even={},
        crowded={},
        stretched=[],
    )
    for n in said["counts"]:
        sets = [readings(year, n) for year in TEST]
        said["even"][n] = {name: study(name, sets) for name in NAMES}
    said["crowded"] = {
        name: study(name, [crowded(year) for year in TEST]) for name in NAMES
    }
    for stretch in STRETCHES:
        r = study(
            "matern32", [readings(year, 1000) for year in TEST], stretch, LENGTHS[5:20]
        )
        said["stretched"].append(
            {k: r["ways"][k] for k in ("left_out", "truth", "median")}
            | dict(score=float(min(r["left_out"])))
        )
    places, _, seen, _ = readings(2015, 1000)
    said["columns"] = [rules(points(places[seen])[:, [j]])["median"] for j in range(3)]
    (HERE / "fits/reach.json").write_text(json.dumps(said) + "\n")
    for label, group in [*said["even"].items(), ("crowded", said["crowded"])]:
        for name, r in group.items():
            print(
                label,
                name,
                {
                    k: (
                        round(v["ell"], 2),
                        round(v["low"], 2),
                        round(v["high"], 2),
                        round(v["error"], 3),
                    )
                    for k, v in r["ways"].items()
                },
            )
    print(
        said["columns"],
        [
            (
                s,
                round(v["left_out"]["ell"], 2),
                round(v["left_out"]["error"], 4),
                round(v["score"], 4),
            )
            for s, v in zip(STRETCHES, said["stretched"])
        ],
    )
