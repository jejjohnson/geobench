"""The exact GP: its five settings in each of the eight windows.

pixi run dvc repro reports/gp-river-plume/dvc.yaml:settings
"""

import json

import numpy as np
from model import GUESS, HERE, WINDOWS, climb, exact_score, named, read

from geobench.tutorials.runs import run_jobs


def one(window):
    day = read(WINDOWS[window])
    theta, best, steps = climb(exact_score, GUESS, day.where, day.y, steps=25)
    return dict(
        first=str(WINDOWS[window]),
        readings=len(day.y),
        spread=float(day.y.std()),
        **named(theta),
        score=best,
        steps=steps,
        theta=theta.tolist(),
    )


if __name__ == "__main__":
    rows = run_jobs(one, [(w,) for w in range(len(WINDOWS))])
    (HERE / "fits/settings.json").write_text(json.dumps(rows, indent=1))
