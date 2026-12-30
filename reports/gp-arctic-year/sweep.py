"""One noise, a window, and two GPs, learned from a few years and judged on the others.

pixi run dvc repro reports/gp-arctic-year/dvc.yaml:sweep
"""

import json

import numpy as np
from model import CONFIG as MODEL
from model import HERE, WAYS, Days

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(name, many, every, draw):
    days = Days()
    first, last = MODEL["climate"]
    years = np.random.default_rng([CONFIG["seed"], draw]).permutation(
        np.arange(first, last + 1)
    )
    way = WAYS[name](*days.of(years[:many], every))
    day, celsius = days.of(years[max(CONFIG["years"]) :])
    grid = np.arange(1.0, 366, CONFIG["grid"])
    f, s = days.truth(grid)
    mean, var, *_ = way.at(grid)
    z = (celsius - way.at(day)[0]) / way.spread(day)
    month = np.minimum((day - 1) // 30.4375, 11).astype(int)
    said = dict(
        way=name,
        many=many,
        every=every,
        draw=draw,
        readings=len(way.x),
        nats=float(way.score(day, celsius).mean()),
        inside=float((abs(z) < 1.645).mean()),
    )
    said |= dict(
        spread_off=float(np.sqrt(np.mean(np.log(way.spread(grid) / s) ** 2))),
        mean_off=float(np.sqrt(np.mean((mean - f) ** 2))),
        mean_in=float(np.mean(abs(mean - f) < 1.645 * np.sqrt(var))),
    )
    if name != "window":
        said["length_f"] = float(np.exp(way.p["length_f"]))
    return said | dict(
        months=[float((abs(z[month == m]) < 1.645).mean()) for m in range(12)]
    )


if __name__ == "__main__":
    from sweep import (
        one as job,
    )  # the processes need it from a module, not from the script that runs

    jobs = [
        (w, n, CONFIG["usual"], d)
        for n in CONFIG["years"]
        for w in WAYS
        for d in range(CONFIG["draws"])
    ]
    jobs += [
        ("two", CONFIG["spaced"], e, d)
        for e in CONFIG["every"]
        if e != CONFIG["usual"]
        for d in range(CONFIG["draws"])
    ]
    rows = run_jobs(job, jobs, cores=4)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/sweep.json").write_text(json.dumps(rows, indent=1))
