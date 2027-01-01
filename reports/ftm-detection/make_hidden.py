"""Leaks of our own in Sentinel-2's pictures of the two test sites, on days when the
valve was shut: what our detector says to each."""

import numpy as np
import pandas as pd
from gas import CONFIG as GAS, HOUR, UNIT, air_mass, plant, tables
from pictures import (
    CONFIG as RULE,
    ELEVEN,
    HERE,
    TWELVE,
    Site,
    empties,
    somewhere,
    strongest,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


CONFIG = read_settings(__file__)
EDDIES = read_settings(HERE.parent / "ftm-mass-balance/make_plumes.py")["rule"]


def plume(rng, wind, world):
    """The gas of 1 kg/h in ppm m, on the fine grid of chapter 11."""
    fine = GAS["leak"]["fine"]
    across, along = CONFIG["box"]
    column = eddy_plume_column(
        rng,
        1 / HOUR,
        wind,
        world["depth"],
        world["strength"],
        GAS["pixel"] / fine,
        (across * fine, along * fine),
        (across * fine / 2, CONFIG["start"] * fine),
        EDDIES,
    )
    return column / UNIT


def over(shape, one, place, turn):
    """A box of gas turned by quarters, with its source at a place of the picture."""
    fine = GAS["leak"]["fine"]
    out = np.zeros([n * fine for n in shape])
    mark = np.zeros([n // fine for n in one.shape], bool)
    mark[CONFIG["box"][0] // 2, CONFIG["start"]] = True
    one, mark = np.rot90(one, turn), np.rot90(mark, turn)
    row, column = np.argwhere(mark)[0]
    top, left = (place[0] - row) * fine, (place[1] - column) * fine
    a, b = max(top, 0), max(left, 0)
    c, d = (
        min(z + n, m) for z, n, m in zip((top, left), one.shape, out.shape, strict=True)
    )
    out[a:c, b:d] = one[a - top : c - top, b - left : d - left]
    return out


def part(name, number):
    """Some leaks in one site, and the strongest line that finds each."""
    site, table = Site(name), tables()
    days, rows = empties(site), []
    seed = [CONFIG["seed"], list(RULE["sources"]).index(name), number]
    rng = np.random.default_rng(seed)
    draw = lambda ends: float(np.exp(rng.uniform(*np.log(ends))))
    for _ in range(CONFIG["each"]):
        world = {k: draw(v) for k, v in CONFIG["worlds"].items()}
        rate, k, place = (
            draw(CONFIG["rates"]),
            int(rng.choice(days)),
            somewhere(site, rng),
        )
        bands, about = site.bands[k], site.about[k]
        gas = rate * over(
            bands.shape[1:], plume(rng, world["wind"], world), place, rng.integers(4)
        )
        eleven, twelve = plant(
            bands[ELEVEN],
            bands[TWELVE],
            gas,
            table[about["craft"]],
            air_mass(about["sun"], about["view"]),
        )
        map_ = site.noises(k, site.dark(eleven, twelve))
        rows.append(
            dict(
                site=name,
                day=about["day"],
                rate=rate,
                wind=world["wind"],
                strongest=strongest(map_, place),
                without=strongest(site.noises(k), place),
            )
        )
    return dict(name=name, number=number, rows=rows)


if __name__ == "__main__":
    import make_hidden  # so that the other processes find the job

    tasks = [(name, n) for name in RULE["sources"] for n in range(CONFIG["parts"])]
    parts = run_jobs(make_hidden.part, tasks, cores=CONFIG["workers"])
    (HERE / "implants").mkdir(exist_ok=True)
    rows = [row for p in parts for row in p["rows"]]
    pd.DataFrame(rows).round(4).to_csv(HERE / "implants/hidden.csv", index=False)
