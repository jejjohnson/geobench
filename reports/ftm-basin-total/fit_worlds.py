"""The air over each reading, and the same fit on worlds we made ourselves: what does it
give back of an emission we know, if the wind it uses is wrong?"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from wide import (
    AREA,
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
PRIOR = read_settings(HERE / "fit_wide.py")["prior"]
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
    """Worlds under one wrong wind: the truth and the fit's answer for both regions."""
    k, table, time = job
    rng = np.random.default_rng([CONFIG["seed"], k])
    wind, lat, lon = read_wind(1 + CONFIG["scale"] * rng.standard_normal())
    size = rng.uniform(*CONFIG["scatter"])
    wrong = wrong_wind(wind, lat, lon, size, rng)
    (blown,) = footprints(table, wrong, lat, lon, rng, [24])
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
    answers, _ = fit.field(prior[:, None], loose, seen)
    for a, b in zip(truth.T, answers.T, strict=True):
        out.append([size, *(m @ x for x in (a, b) for m in (NEW_MEXICO, PERMIAN))])
    return out


if __name__ == "__main__":
    table = read_cells()
    wind, lat, lon = read_wind()
    rng = np.random.default_rng(CONFIG["seed"])
    half, day = footprints(table, wind, lat, lon, rng, [12, 24])
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        jobs = [(k, table, day) for k in range(CONFIG["winds"])]
        rows = np.concatenate([np.array(r) for r in pool.map(one_wind, jobs)])
    np.savez_compressed(
        HERE / "fits/footprints.npz",
        **table,
        half=half.astype("f2"),
        day=day.astype("f2"),
        worlds=rows,
        shape=SHAPE,
    )
