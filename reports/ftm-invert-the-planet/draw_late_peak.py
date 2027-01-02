"""The figures of tutorial 33.6, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import WORDS, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "recipe": "Water times warmth",
    "season": "Three seasons for the same wetlands",
    "north": "The north, asked through the air",
    "peaks": "When is the peak?",
    "delay": "What a month of delay does to the air",
    "parts": "Region by region",
}


if __name__ == "__main__":
    f = fit("late_peak")
    groups = f["groups"]
    draw(
        "late_peak",
        "methane-late-peak",
        FIGURES,
        dict(
            names=[WORDS[n] for n in f["names"]],
            parts=thin(f["regions"]),
            groups=thin(
                {
                    k: {n: w for n, w in v.items() if n != "simple"}
                    for k, v in groups.items()
                }
            ),
            delay=dict(
                maps=packed(f["delay"]["column"], 20.0),
                by_month=thin(f["delay"]["by_month"]),
                **thin(
                    {
                        k: f["delay"][k]
                        for k in ("tg", "sat", "flasks", "most", "sigma", "back")
                    }
                ),
            ),
            known=thin(f["known"]),
            warm=thin(f["cells"]),
        ),
        [["wetlands", n] for n in f["names"]],
        np.array(f["map"]),
    )
