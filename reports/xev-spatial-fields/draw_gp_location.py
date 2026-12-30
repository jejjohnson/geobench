"""The figures of tutorial 13.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_gp_location
"""

import json

import numpy as np
from fields import CONFIG as FIELDS, HERE
from fit_location import CONFIG as FIT
from rain import gauges, stations
from sheets import network, short
from show import show

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "places": "Stations that teach, gauges that test",
    "wiggles": "What a lengthscale means",
    "weights": "Where a guess comes from",
    "field": "The map, and how sure it is",
    "lengths": "One lengthscale at a time",
    "tests": "Gauges that no fit has seen",
    "wrong": "Which gauges it gets wrong",
}


def running(x, y):
    """The mean of `y` near each height, with a bell of a fixed width."""
    at = np.arange(*CONFIG["heights"])
    bell = np.exp(-0.5 * ((at[:, None] - x) / CONFIG["bell"]) ** 2)
    return [[int(a), round(float(v), 3)] for a, v in zip(at, bell @ y / bell.sum(1), strict=True)]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/location.json").read_text())
    maps = np.load(HERE / "fits/location.npz")
    _, _, y = stations()
    new, tops = gauges()
    show(
        "gp_location",
        "xev_gp_location.md",
        "iberia-gp-location",
        FIGURES,
        network()
        | dict(
            centre=FIELDS["kinds"]["rain"]["centre"][0],
            vote=[rounded(v, 4) for v in fit["vote"]],
            middles=rounded(np.nanmedian(y, 1), 1),
            dial=[{k: round(v, 4) for k, v in row.items()} for row in fit["dial"]],
            length=rounded(fit["votes"]["length"][0], 1),
            nearest=fit["nearest"],
            gauges=dict(
                lat=rounded(new.lat, 3),
                lon=rounded(new.lon, 3),
                high=new.altitude.round().astype(int).tolist(),
                names=[short(n) for n in new.name],
                middles=rounded(np.nanmedian(tops, 1), 1),
                off=rounded(fit["off"], 3),
            ),
            gaugeYears=int(np.isfinite(tops).sum()),
            cells={k: [rounded(r, 1) for r in maps[k]] for k in ("smooth", "place")},
            ask=CONFIG["ask"],
            tests=fit["tests"],
            far=FIT["far"],
            high=FIT["high"],
            means=running(new.altitude.to_numpy(float), np.array(fit["off"])),
        ),
    )
