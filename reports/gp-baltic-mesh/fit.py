"""The settings with the highest score on all casts, for every model of the page, and the maps of two of them.

    pixi run dvc repro reports/gp-baltic-mesh/dvc.yaml:fit

Writes `fits/settings.json`, and `fits/maps.npz`: the mean and the error bar at the nodes of the 12 km mesh.
"""

from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import model
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Model(NamedTuple):
    mesh: str = "20"
    even: bool = False  # the evened prior, or straight from the equation
    region: bool = True  # a noise per region, or one for all casts
    month: bool = False  # a mean per cell and month instead of single casts


MODELS = {
    "straight": Model("box"),
    "water": Model(),
    "evened": Model(even=True),
    "one_noise": Model(region=False),
    "water_40": Model("40"),
    "water_12": Model("12"),
    "water_6": Model("6"),
    "straight_months": Model("box", month=True),
    "months": Model("12", month=True),
}
MAP = CONFIG["map"]


def fitted(one, keep):
    """The settings of one model from the casts in `keep`, and what it needs to predict."""
    places, salt, day = model.casts()
    grid = model.cells(places)
    noise = model.restless(grid, salt, keep) if one.region else np.ones(len(salt))
    x, y, factor = places[keep], salt[keep], noise[keep]
    if one.month:
        x, y, factor = model.by_month(
            model.Cells(grid.of[keep], None, None), x, y, day[keep], factor
        )
    middle = y.mean()
    sea = model.mesh(one.mesh)
    said = model.listen(model.reads(sea, x), y - middle, factor)
    settings, score = model.fit(sea, said, one.even)
    lu, mean = model.posterior(
        model.prior(sea, settings.range, settings.size, one.even), said, settings.noise
    )
    return settings, score, sea, lu, mean + middle, noise * settings.noise


def whole(name):
    settings, score, sea, lu, mean, noise = fitted(
        MODELS[name], np.ones(len(model.casts()[1]), bool)
    )
    row = dict(
        settings._asdict(),
        score=score,
        nodes=len(sea.nodes),
        edges_per_range=settings.range / sea.edge,
    )
    row |= dict(noise_low_mid_high=np.percentile(noise, (5, 50, 95)).tolist())
    print(name, row, flush=True)
    return row, (mean, model.spread(lu)) if name == MAP else None


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(MODELS, pool.map(whole, MODELS), strict=True))
    model.save("settings.json", {name: row for name, (row, _) in found.items()})
    mean, sd = found[MAP][1]
    np.savez_compressed(model.HERE / "fits/maps.npz", mean=mean, sd=sd)
