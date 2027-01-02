"""The figures of tutorial 32.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit, packed
from planet import over_globe

from geobench.tutorials.digits import thin


FIGURES = {
    "kernel": "How much of each height a satellite sees",
    "cost": "What it costs to leave the kernel out",
    "looks": "Where and when the satellite looks",
    "against": "The satellite and the model, seen alike",
    "stations": "A station on a mountain isn't on the ground",
    "planes": "A plane from pole to pole",
}


if __name__ == "__main__":
    f = fit("seen")
    a, looks = f["against"], np.array(f["looks"])
    said, says = (np.array(a[k], float) for k in ("said", "says"))
    middle = round(float(np.nanmean(said)))
    stations = f["stations"]
    for name in ("seen", "right", "floor"):  # from the mean of the stations
        base = "right" if name == "floor" else name
        mean = np.mean([s[base] for s in f["stations"]])
        stations = [
            dict(s, **{name: round(s[name] - mean, 1)}) if name in s else s
            for s in stations
        ]
    draw(
        "what_it_sees",
        "methane-what-it-sees",
        FIGURES,
        dict(
            kernel=thin(f["kernel"]),
            cost=thin(f["cost"], 3),
            looks=dict(
                maps=packed(looks),
                seen=thin(over_globe(looks > 0), 3),
            ),
            against=dict(
                maps=packed([said - middle, says - middle]),
                middle=middle,
            ),
            stations=stations,
            planes=thin(f["planes"], 3),
        ),
    )
