"""The figures of tutorial 1.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from chain import CONFIG, SIZE, SOURCE, STATION
from drawing import draw, fit, packed, photo

from geobench.tutorials.digits import thin


FIGURES = {
    "steps": "One leak after each step",
    "outlined": "Where do you draw the line?",
    "links": "One link at a time",
    "mistakes": "Four errors of 20 %",
    "teams": "Five teams and a meter",
    "hidden": "Two errors that hide each other",
}


if __name__ == "__main__":
    f, teams = fit("chain"), fit("teams")
    shown = f["shown"]
    cut = slice(*CONFIG["rows"])
    light, bare = np.array(shown["light"])[:, cut], np.array(shown["bare"])[:, cut]
    columns = CONFIG["grid"]["cells"][1]
    steps = [
        s | dict(mask=s["mask"][cut.start * columns : cut.stop * columns])
        for s in shown["steps"]
    ]
    draw(
        "one_pass",
        "methane-one-pass",
        FIGURES,
        dict(
            size=SIZE,
            source=[SOURCE[0] - cut.start, SOURCE[1]],
            wind=STATION["wind"],
            rate=STATION["rate"],
            weaker=thin(f["weaker"]),
            noise=thin(f["noise"]["ground"], 2),
            shown=dict(
                gas=packed(np.array(shown["gas"])[cut], 1),
                reading=packed(np.array(shown["reading"])[cut], 1),
                methane=photo(light[0]),
                beside=photo(light[1]),
                deepest=thin(float((1 - light[0] / bare[0]).max())),
                steps=thin(steps),
            ),
            rates=thin(f["rates"]),
            teams=thin(teams),
        ),
    )
