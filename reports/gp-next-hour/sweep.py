"""Every model at four stations: what passes between the layers, what is averaged, and how many ways there are.

pixi run dvc repro reports/gp-next-hour/dvc.yaml:kinds reports/gp-next-hour/dvc.yaml:numbers
"""

import json
import sys

from model import CONFIG as MODEL
from model import HERE, KINDS, one

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def kinds():
    tasks = [
        (kind, station, seed, {})
        for kind in KINDS
        for station in CONFIG["station"]
        for seed in CONFIG["seeds"]
    ]
    return [*tasks, *(("analogs", station, 0, {}) for station in CONFIG["station"])]


def numbers():
    tasks = [
        (kind, dict(ways=ways))
        for ways in CONFIG["ways"]
        for kind in ("samples_log", "points_log")
    ]
    tasks += [("points_log", dict(weight=weight)) for weight in CONFIG["weights"]]
    return [
        (kind, station, CONFIG["seeds"][0], more)
        for kind, more in tasks
        for station in CONFIG["station"]
    ]


if __name__ == "__main__":
    part = sys.argv[1]
    assert MODEL["ways"] not in CONFIG["ways"]
    rows = run_jobs(one, dict(kinds=kinds, numbers=numbers)[part](), cores=4)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{part}.json").write_text(json.dumps(rows, indent=1))
