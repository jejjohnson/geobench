"""Time the filter on one core: one reading, and all 19 days of one recorder.

    pixi run dvc repro reports/gp-tide-stream/dvc.yaml:timing

Writes `fits/timing.csv`, on the machine that ran it."""

import numpy as np
import pandas as pd
from model import HERE, HOUR, STATION, listen, readings, sea, sweep

from geobench.core.timing import best_seconds


if __name__ == "__main__":
    stations, y, _ = readings()
    y = y[stations.index(STATION)]
    settings = pd.read_csv(HERE / "fits/settings.csv").set_index(["model", "setting"])[
        "best"
    ]
    model = sea(**settings["with ripples"].to_dict())
    use = np.isfinite(y)
    plan = sweep(model, use)
    note = best_seconds(lambda: sweep(model, use), 3)
    mean = best_seconds(lambda: listen(model, plan, y), 3)
    late = {
        name: value[-HOUR:] for name, value in plan.items() if name in ("gains", "S")
    }
    fixed = best_seconds(lambda: listen(model, late, y[-HOUR:]), 20) / HOUR
    rows = [
        ("one reading", (note + mean) / len(y)),
        ("one reading, fixed gain", fixed),
        ("19 days", note + mean),
    ]
    pd.DataFrame(rows, columns=["work", "seconds"]).to_csv(
        HERE / "fits/timing.csv", index=False
    )
