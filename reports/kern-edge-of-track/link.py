"""The numbers of page 8.1: is a channel related to the angle? Half a minute on four cores."""

import json
import time

import numpy as np
from track import HERE, by_angle, centred, cka, hsic, looks, standard, table

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CHANNELS, LENGTHS, COUNTS = CONFIG["channels"], CONFIG["lengths"], CONFIG["counts"]
LENGTH, ALARMS = CONFIG["length"], CONFIG["false_alarms"]
RULES = ("line", "distance", *LENGTHS)


def chance(first, second, rng, times=CONFIG["shuffles"]):
    """How often shuffled pairs give a dependence that is at least as large. The real pairs count as one of the shuffles."""
    A, B = centred(first), centred(second)
    real = (A * B).sum()
    orders = (rng.permutation(len(A)) for _ in range(times))
    return (1 + sum((A * B[np.ix_(p, p)]).sum() >= real for p in orders)) / (1 + times)


def variable(d, name, rng):
    """A channel, the water vapour, or a channel whose looks we have shuffled."""
    if name == "water":
        return d["water"]
    values = d["heat"][:, int(name.split()[0]) - 1]
    return rng.permutation(values) if name.endswith("shuffled") else values


def found(name, count, seed):
    """For each kernel: is the link with the angle found in `count` looks?"""
    d, rng = looks(), np.random.default_rng([seed, count])
    rows = rng.choice(len(d["water"]), count, replace=False)
    x, s = (standard(v[rows]) for v in (variable(d, name, rng), standard(d["angle"])))
    return {
        str(r): float(chance(table(x, r), table(s, r), rng) <= ALARMS) for r in RULES
    }


def water_link(number, count, seed):
    """Water vapour and angle in one pass, or in all of them (`number` is None): the chance of a link that large in shuffled pairs."""
    d, rng = (
        looks(),
        np.random.default_rng([seed, count, 99 if number is None else number]),
    )
    pool = len(d["water"]) if number is None else np.flatnonzero(d["passage"] == number)
    rows = rng.choice(pool, count, replace=False)
    x, s = standard(d["water"][rows]), standard(d["angle"][rows])
    return dict(chance=chance(table(x, LENGTH), table(s, LENGTH), rng))


if __name__ == "__main__":
    began, d = time.perf_counter(), looks()
    said = dict(channels=CHANNELS, counts=COUNTS, rules=[str(r) for r in RULES])
    rng = np.random.default_rng(CONFIG["seed"])
    rows = rng.choice(len(d["water"]), CONFIG["many"], replace=False)
    s = standard(d["angle"][rows])
    said["values"] = {}
    for name in (*CHANNELS, "water"):
        x = standard(variable(d, name, rng)[rows])
        mean, spread = by_angle(variable(d, name, rng), d["angle"], 24)
        said["values"][name] = dict(
            correlation=float(np.corrcoef(x, s)[0, 1]),
            hsic=hsic(table(x, LENGTH), table(s, LENGTH)),
            cka=cka(table(x, LENGTH), table(s, LENGTH)),
            distance=cka(table(x, "distance"), table(s, "distance")),
            line=cka(table(x, "line"), table(s, "line")),
            mean=mean.tolist(),
            spread=spread.tolist(),
            shuffled=cka(table(rng.permutation(x), LENGTH), table(s, LENGTH)),
        )
    names = (*CONFIG["tested"], CONFIG["tested"][0] + " shuffled")
    tasks = [(n, c, k) for n in names for c in COUNTS for k in range(CONFIG["draws"])]
    got = run_jobs(found, tasks)
    said["found"] = {
        n: {
            r: [
                float(np.mean([g[r] for g, t in zip(got, tasks, strict=True) if t[:2] == (n, c)]))
                for c in COUNTS
            ]
            for r in said["rules"]
        }
        for n in names
    }  # fmt: skip
    said["water"] = {
        name: [g["chance"] for g in run_jobs(water_link, tasks)]
        for name, tasks in {
            "one pass": [(p, CONFIG["few"], 0) for p in range(d["passage"].max() + 1)],
            "all passes": [(None, CONFIG["few"], k) for k in range(CONFIG["repeats"])],
            "all passes, more looks": [
                (None, CONFIG["more"], k) for k in range(CONFIG["repeats"])
            ],
        }.items()
    }
    # looks for the figures and for the page's code
    few = np.sort(rng.choice(len(d["water"]), CONFIG["carried"], replace=False))
    said["looks"] = dict(
        angle=d["angle"][few].tolist(),
        water=d["water"][few].tolist(),
        heat={c: d["heat"][few, int(c) - 1].tolist() for c in CHANNELS},
    )
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/link.json").write_text(json.dumps(said) + "\n")
    for n, v in said["values"].items():
        print(n, {k: round(q, 4) for k, q in v.items() if not isinstance(q, list)})
    for n, v in said["found"].items():
        print(n, v)
    for n, v in said["water"].items():
        print(n, "link found in", sum(c <= ALARMS for c in v), "of", len(v))
    print(round(said["seconds"], 1), "s")
