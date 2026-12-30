"""The figures of tutorial 23.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-cube/dvc.yaml:draw_station_or_cell
"""

import json

import numpy as np
from boards import draw, land
from cube import HERE
from fit_gauges import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "city": "València's gauge and its cell",
    "curves": "Two return-level curves for one place",
    "square": "What a square keeps of a point",
    "kept": "What the cell keeps of each gauge",
    "ways": "Four ways to guess an unseen gauge",
    "converted": "From the cells to the gauges",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/gauges.json").read_text())
    area = json.loads((HERE / "fits/area.json").read_text())
    with np.load(HERE / "fits/gauges.npz") as f:
        kept = dict(f)
    long, town = kept["long"], fit["city"]
    draw(
        "station_or_cell",
        "valencia-station-or-cell",
        FIGURES,
        dict(
            map=land(),
            other=land(kept["grid_lat"], kept["grid_lon"]),
            city={k: rounded(town[k], 1) for k in ("gauge", "cell", "cell_on_day", "gauge_on_day")} | dict(years=town["years"]),
            periods=FIT["periods"],
            curves=rounded(town["curves"], 1),
            sides=area["sides"],
            square={k: dict(square=rounded(v["square"], 4), cell=rounded(v["cell"], 4)) for k, v in area["curves"].items()},
            pairs=[dict(away=rounded(p["away"], 1), ratio=rounded(p["ratio"], 3), sea=p["sea"], names=p["names"], years=p["years"]) for p in area["pairs"]],
            gauges={k: rounded(kept[k][long], 3) for k in ("lat", "lon", "kept", "top")} | dict(sea=kept["sea"][long].astype(int).tolist(), years=kept["years"][long].tolist()),
            means={k: rounded(v["ratio"], 3) for k, v in fit["kept"].items()},
            ways=CONFIG["ways"],
            models={k: dict(gain=rounded(v["gain"], 2), **{p: rounded(list(v[p]["passed"].values()), 3) for p in ("all", "sea", "inland")}) for k, v in fit["models"].items()},
            gauge_map=pack(kept["gauge_map"].T, "u2", scale=10),
            cell_map=pack(kept["cell_map"], "u2", scale=10),
        ),
    )
