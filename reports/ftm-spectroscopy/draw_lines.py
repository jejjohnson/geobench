"""The figures of tutorial 7.1, from the saved numbers of `fit_lines.py`."""

import json

import numpy as np
from lines import C2
from panels import HERE, draw, thin

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(HERE / "fit_lines.py")
FIGURES = {
    "gases": "Where five gases have their lines",
    "record": "One line of the list, field by field",
    "heat": "Heat moves the strength from line to line",
    "widths": "Collisions below, speed above",
    "levels": "One line of methane at five heights",
}

if __name__ == "__main__":
    fit = json.loads((HERE / "fits/lines.json").read_text())
    found = {}
    for gas, v in fit["sticks"]["gases"].items():
        bins = np.array(v["bins"])
        found[gas] = dict(
            count=v["count"],
            bins=pack(np.log10(np.maximum(bins, 1e-40)), "i2", scale=100),
        )
    heat, size = fit["heat"], np.array(fit["heat"]["lines"]["size"])
    offset, look = np.array(fit["offset"]), np.array(fit["look"])
    draw(
        "lines",
        "methane-lines-hitran",
        FIGURES,
        dict(
            sticks=dict(
                first=fit["sticks"]["edges"][0], step=CONFIG["bins"], gases=found
            ),
            bands=CONFIG["bands"],
            records=fit["records"],
            c2=C2,
            heat=dict(
                temperatures=thin(heat["temperatures"]),
                q=thin(heat["q"], 5),
                total=thin(heat["total"], 5),
                energy=pack(heat["lines"]["energy"], "u2"),
                size=pack(size / size.max(), "u1", scale=255),
            ),
            width=thin(fit["width"]),
            shapes=[
                {
                    **thin({k: v for k, v in s.items() if k not in ("shape", "sum")}),
                    "shape": pack(s["shape"], "f4"),
                    "sum": pack(s["sum"], "f4"),
                }
                for s in fit["shapes"]
            ],
            offset=[float(offset[0]), CONFIG["zoom"][2]],
            look=[float(look[0]), CONFIG["look"][2]],
        ),
    )
