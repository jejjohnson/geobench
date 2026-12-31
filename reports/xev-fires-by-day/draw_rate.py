"""The figures of tutorial 22.1, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:draw_rate
"""

import json

import numpy as np
from by_day import HERE, Days
from drawn import country, show
from fit_rate import CONFIG as FIT
from maps import dots

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "months": "The fires of each month, on the map",
    "clocks": "One clock for the country, or one for each place",
    "apart": "Is it a map times a clock?",
    "weather": "What the weather of the day does",
    "days": "The rate on one day",
    "daily": "Fires a day in the hidden years",
    "ladder": "What each step is worth",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/rate.json").read_text())
    days, logs = Days(), np.load(HERE / "fits/rate.npy")
    fires = days.fires
    at = days.dates.get_indexer(FIT["shown"])
    per = 1000 / days.area
    shown = [
        dict(
            day=day,
            at=dots(fires[fires.day == t][["x", "y"]]),
            sums=rounded(np.exp(logs[:, :, n]).sum(1), 1),
            place=pack(np.exp(logs[0, :, n]) * per, "f4"),
            weather=pack(np.exp(logs[1, :, n]) * per, "f4"),
        )
        for n, (day, t) in enumerate(zip(FIT["shown"], at, strict=True))
    ]
    place = country(days)
    # where the regions of the figure meet, on the map
    rows = np.array([days.places[:, 0], days.north])
    cuts = [float(np.interp(v, *rows[:, np.argsort(rows[0])])) for v in sorted(low for low, _ in FIT["regions"].values())[1:]]
    some = fires.iloc[:: FIT["every"]]
    show(
        "space_time_rate",
        "portugal-fires-rate",
        FIGURES,
        dict(
            country=place,
            cuts=rounded(cuts, 1),
            fires=dict(at=dots(some[["x", "y"]]), month=pack(some.when.dt.month.to_numpy() - 1, "u1")),
            regions={k: {a: rounded(b, 0) if a != "fires" and a != "fitted" else ({c: rounded(d, 0) for c, d in b.items()} if a == "fitted" else b) for a, b in v.items()} for k, v in fit["regions"].items()},
            apart={k: rounded(v, 0) for k, v in fit["apart"].items()},
            curves=fit["curves"],
            shown=shown,
            daily=fit["daily"],
            years=fit["years"],
            scores=fit["scores"],
            lead=fit["lead"],
        ),
    )
