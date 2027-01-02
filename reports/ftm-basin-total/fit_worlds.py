"""The air over each reading, and the same fit on worlds we made ourselves: what does it
give back of an emission we know, if the wind it uses is wrong?"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from wide import (
    AREA,
    CONFIG as MAP,
    HERE,
    SHAPE,
    Fit,
    footprints,
    read_cells,
    read_wind,
    region,
    slopes,
    wrong_wind,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIDE = read_settings(HERE / "fit_wide.py")
PRIOR = WIDE["prior"]
HOURS = MAP["footprint"]["hours"]  # how long air is followed: some, ours, more
NEW_MEXICO, PERMIAN = (region(r).ravel() for r in ("new_mexico", "permian"))


def sources():
    """Maps of where the basin's gas may come from, each a share by cell; and the EPA's
    list for everything outside the basin, t/h."""
    with np.load(HERE / "data/ground.npz") as held:
        g = {k: held[k] for k in held.files}
    listed = sum(g[f"list_2020_{k}"] for k in ("oil_gas", "cows", "waste", "other"))
    maps = dict(
        gas=g["gas"], oil=g["oil"], wells=g["wells"], epa=g["list_2020_oil_gas"]
    )
    maps = {k: v * PERMIAN / (v * PERMIAN).sum() for k, v in maps.items()}
    return maps, np.clip(listed - g["list_2020_oil_gas"] * PERMIAN, 0, None)


def start(maps, other, total=None):
    """The map the fit starts from, and how far each cell may be from it."""
    shares = (maps["gas"] + maps["oil"] + maps["wells"]) / 3
    prior = shares * (PRIOR["total"] if total is None else total) + other
    return prior, np.sqrt(prior**2 + PRIOR["floor"] ** 2)


def world(maps, other, rng):
    """One made map of emission, t/h by cell."""
    shares = rng.dirichlet(np.ones(len(maps))) @ np.stack(list(maps.values()))
    shares = shares * np.exp(rng.normal(0, CONFIG["lumps"], AREA.size))
    out = other * rng.uniform(*CONFIG["other"])
    for where, span in (
        (NEW_MEXICO, CONFIG["new_mexico"]),
        (1 - NEW_MEXICO, CONFIG["rest"]),
    ):
        part = shares * where
        out = out + part / part.sum() * np.exp(rng.uniform(*np.log(span)))
    return out


def one_wind(job):
    """Worlds under one wrong wind: the truth and the fit's answer for both regions, with
    all looks and with those of some weeks. Their gas is older than what the fit follows.
    Worlds of wind 0 are blown about exactly as the fit believes."""
    k, table, time = job
    rng = np.random.default_rng([CONFIG["seed"], k])
    if k:
        wind, lat, lon = read_wind(1 + CONFIG["scale"] * rng.standard_normal())
        wrong = wrong_wind(wind, lat, lon, rng.uniform(*CONFIG["scatter"]), rng)
        (blown,) = footprints(table, wrong, lat, lon, rng, HOURS[-1:])
    else:
        blown = time
    maps, other = sources()
    prior, loose = start(maps, other)
    fit = Fit(table, slopes(table, time))
    left = fit.y - fit.slope @ fit.field(prior, loose)[0]
    truth = np.stack([world(maps, other, rng) for _ in range(CONFIG["each"])], 1)
    seen = fit.strip(slopes(table, blown) @ truth.astype("f4"))
    # what our fit left of the real readings is the noise, each look with either sign
    sign = rng.choice([-1, 1], (fit.look.max() + 1, CONFIG["each"]))[fit.look]
    seen = seen + left[:, None] * sign
    out = []
    first, last = WIDE["weeks"]
    weeks = np.flatnonzero((fit.month >= first) & (fit.month < last))
    maps = [fit.field(prior[:, None], loose, seen, looks=w)[0] for w in (None, weeks)]
    for three in zip(truth.T, *(m.T for m in maps), strict=True):
        out.append([k, *(m @ x for x in three for m in (NEW_MEXICO, PERMIAN))])
    return out


if __name__ == "__main__":
    table = read_cells()
    wind, lat, lon = read_wind()
    rng = np.random.default_rng(CONFIG["seed"])
    half, day, two = footprints(table, wind, lat, lon, rng, HOURS)
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        jobs = [(k, table, day) for k in range(CONFIG["winds"] + 1)]
        rows = np.concatenate([np.array(r) for r in pool.map(one_wind, jobs)])
    np.savez_compressed(
        HERE / "fits/footprints.npz",
        **table,
        half=half.astype("f2"),
        day=day.astype("f2"),
        two=two.astype("f2"),
        worlds=rows,
        shape=SHAPE,
    )
