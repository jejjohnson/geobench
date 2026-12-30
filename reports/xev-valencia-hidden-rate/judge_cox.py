"""Can 40 years tell a hidden rate from rain that brings rain? Records made with each, both fitted to the seen years and scored on the hidden ones. Writes `fits/cox_judged.json`.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:judge_cox
"""

import json

import numpy as np
from hidden import (
    CONFIG as HIDDEN,
    FITS,
    NUMBERS,
    day_by_day,
    made,
    peak,
    record,
    unpacked,
)
from rain import design, fit, make, score, season

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(truth, seed):
    """A made record: how much better the hidden rate finds the hidden years than the Hawkes process."""
    rain, wet, there, late = record()
    waves, x, rng = (
        season(rain.index),
        design("season", rain.index),
        np.random.default_rng([CONFIG["seed"], seed]),
    )
    cox = json.loads((FITS / "cox.json").read_text())
    top = np.array(cox["peak"])
    if truth == "hidden":
        numbers = zip(NUMBERS, unpacked(top), strict=True)
        new = made({k: np.asarray(v)[None] for k, v in numbers}, waves, rng)[:, 0]
    elif truth == "hawkes":
        new = make(fit("season", x, wet, there), x, 1, rng)[:, 0]
    else:
        new = wet
    new, seen = new.astype(float), there & ~late
    calm = score(fit("season", x, new, seen, children=False), x, new, there & late)
    hawkes = score(fit("season", x, new, seen), x, new, there & late)
    numbers = unpacked(peak(waves, new, seen, HIDDEN["fit_cells"], start=top))
    chances = day_by_day(*numbers, waves, new, there, cells=HIDDEN["fit_cells"])[0]
    hidden = float(chances[late].sum())
    return dict(
        truth=truth,
        hawkes=hawkes - calm,
        hidden=hidden - calm,
        spread=float(numbers[2]),
        memory=float(numbers[3]),
    )


if __name__ == "__main__":
    tasks = [("record", 0)] + [
        (truth, k) for truth in ("hidden", "hawkes") for k in range(CONFIG["records"])
    ]
    rows = run_jobs(one, tasks, cores=CONFIG["cores"])
    for truth in ("record", "hidden", "hawkes"):
        gain = np.array(
            [r["hidden"] - r["hawkes"] for r in rows if r["truth"] == truth]
        )
        print(truth, (gain > 0).mean(), np.quantile(gain, (0.5, 0.05, 0.95)))
    (FITS / "cox_judged.json").write_text(json.dumps(rows))
