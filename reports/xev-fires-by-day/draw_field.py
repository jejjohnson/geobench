"""The figures of tutorial 22.6, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:draw_field
"""

import json

import numpy as np
from by_day import HERE, Days
from drawn import country, show
from maps import dots
from score_field import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "made": "A field that reaches and remembers",
    "left": "What the rate leaves over",
    "parts": "Three parts of the field",
    "tomorrow": "The forecast for the next day",
    "field": "The field on one day",
    "ladder": "How far ahead does it help?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/field.json").read_text())
    saved, days = np.load(HERE / "fits/field.npz"), Days()
    fires, per = days.fires, 1000 / days.area
    at = days.dates.get_indexer(FIT["shown"])
    shown = [
        dict(
            day=day,
            at=dots(fires[fires.day == t][["x", "y"]]),
            came=int((fires.day == t).sum()),
            sums=rounded([np.exp(saved[k][:, n]).sum() for k in ("none", "ahead")], 2),
            field=pack(saved["ahead"][:, n] - saved["none"][:, n], "f4"),
            none=pack(np.exp(saved["none"][:, n]) * per, "f4"),
            ahead=pack(np.exp(saved["ahead"][:, n]) * per, "f4"),
        )
        for n, (day, t) in enumerate(zip(FIT["shown"], at, strict=True))
    ]
    # the shift of the level belongs to the slowest part
    slow, level = fit["series"]["parts"], fit["numbers"][FIT["main"]]["level"]
    slow["years"] = rounded(np.array(slow["years"]) + level, 3)
    show(
        "space_time_gp",
        "portugal-fires-field",
        FIGURES,
        dict(
            country=country(days),
            shown=shown,
            leads=FIT["leads"],
            **{k: fit[k] for k in ("left", "far", "series", "years", "more", "against", "slow", "inside")},
        ),
    )
