"""The log-Gaussian Cox process with a number of its own for each cell, by NUTS on finer and finer meshes, for tutorial 21.3. An hour.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_lgcp_own
"""

import json

from cox import Cox
from fires import HERE, Land
from fit_lgcp_nuts import CONFIG as CHAIN, run
from fit_lgcp_reach import made_counts

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def job(name, edge):
    """One chain on one mesh, for the fires or for a made summer with crowded cells."""
    land = Land()
    if name == "made":
        counts = made_counts(land, Cox(land).Z, True, 0)
    else:
        counts = land.counts(land.fires[land.fires.year == CHAIN["year"]])
    return dict(edge=edge) | run(land, counts, edge, CONFIG["prior"], CONFIG["begin"])[0]


if __name__ == "__main__":
    tasks = [(name, edge) for name, edges in CONFIG["edges"].items() for edge in edges]
    tasks.sort(key=lambda t: t[1])  # the finest meshes first: they take longest
    rows = run_jobs(job, tasks, cores=CONFIG["workers"], tasks_per_process=1)
    found = {name: [] for name in CONFIG["edges"]}
    for (name, _), row in reversed(list(zip(tasks, rows, strict=True))):
        found[name].append(row)
    (HERE / "fits/lgcp_own.json").write_text(json.dumps(found))
