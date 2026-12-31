"""The figures of tutorial 22.2, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:draw_sizes
"""

import json

import numpy as np
from by_day import HERE, Days
from drawn import country, show
from fit_sizes import CONFIG as FIT

from geobench.tutorials.figures import rounded


FIGURES = {
    "calendar": "Fires a day, and hectares a day",
    "chances": "How many fires grow, along the weather",
    "worth": "What is worth knowing when a fire begins",
    "watch": "Where and when to watch",
    "years": "The hectares of a year",
    "alike": "Are neighbours alike in size?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/sizes.json").read_text())
    days = Days()
    burned = np.bincount(days.fires.day, days.fires.area, len(days.dates))
    show(
        "space_time_marks",
        "portugal-fires-sizes",
        FIGURES,
        dict(
            country=country(days),
            record=dict(fires=days.counts.sum(0).astype(int).tolist(), area=rounded(burned, 0)),
            top=FIT["top"],
            **{k: fit[k] for k in ("hidden", "passing", "ways", "guard", "sums", "inside", "alike")},
        ),
    )
