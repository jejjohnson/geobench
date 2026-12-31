"""The figures of tutorial 24.3, from the saved fits. Nothing is fitted here."""

import numpy as np
from cases import HERE, read
from panels import draw, grid, thin
from sea import CONFIG as SEA

from geobench.tutorials.figures import pack


FIGURES = {
    "record": "Every day of the Mediterranean",
    "season": "One year against its line",
    "warmer": "The same weather in a warmer sea",
    "forecast": "Told in 2003, seen by 2025",
    "maps": "Days in a heatwave, cell by cell",
}


if __name__ == "__main__":
    fit = read("sea")
    with np.load(HERE / "fits/sea.npz") as f:
        kept = dict(f)
    told = fit["forecast"]
    draw(
        "marine_heatwaves",
        "mediterranean-marine-heatwaves",
        FIGURES,
        dict(
            map=grid(kept["latitude"], kept["longitude"], "seas"),
            years=fit["years"],
            globe=thin(fit["globe"], 4),
            anomaly=pack(kept["anomaly"], "i2", scale=10000),
            room=pack(kept["room"], "i2", scale=10000),
            weather=pack(kept["weather"], "i2", scale=10000),
            rule=dict(days=SEA["days"], gap=SEA["gap"]),
            starts=fit["starts"],
            days=fit["days"],
            line=thin(fit["line"], 5),
            shifts=thin(fit["experiment"]["shifts"], 5),
            by_starts=thin(fit["experiment"]["starts"], 4),
            by_days=thin(fit["experiment"]["days"], 4),
            told={k: thin(told[k], 4) for k in ("starts", "days")},
            total={k: thin(told["score"][k]["total"], 4) for k in ("starts", "days")},
            rivals=thin(told["rivals"], 4),
            split=told["split"],
            maps={k: pack(kept[k], "i2", scale=10) for k in ("days", "days_still", "days_old")},
        ),
    )
