"""The numbers of 19.2: from a mass to a rate, and which length goes with it."""

import json

import numpy as np
from balance import (
    HERE,
    SOURCE,
    Ground,
    Plumes,
    distance,
    draw_mask,
    leaks,
    mass_and_length,
    save,
    spread,
    winds_that_fit,
)
from fit_mask import CONFIG as MASK, station
from scipy.spatial import ConvexHull

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gaussian_plume import gaussian_plume_column


CONFIG = read_settings(__file__)
HOUR = 3600
WIND = read_settings(HERE / "make_plumes.py")["shown"]["station"]["wind"]


def so_far(gas, kg, size):
    """The mass up to each distance downwind of the leak, kg."""
    return (gas[:, SOURCE[1] :].sum(0) * kg).cumsum()


def rates(pairs, wind):
    """The rate that each length gives with a wind, kg/h, and what it is made of."""
    return {
        n: dict(mass=m, long=long, rate=wind * m / long * HOUR)
        for n, (m, long) in pairs.items()
    }


def smooth(ground):
    """The smooth plume of the contents page, without any noise."""
    one, size = CONFIG["smooth"], ground.size
    across, along = one["cells"]
    x = (np.arange(along) + 0.5) * size
    y = (np.arange(across) - across // 2) * size
    gas = gaussian_plume_column(one["rate"] / HOUR, one["wind"], x, y, size).T
    gas = gas / ground.unit
    source = across // 2, 0
    # the richest pixels that hold so much of the gas
    rich = np.sort(gas.ravel())[::-1]
    share = rich.cumsum() / rich.sum()
    mask = gas >= rich[np.searchsorted(share, one["kept"])]
    pairs = mass_and_length(gas, mask, ground, source)
    reach = (np.nonzero(mask)[1].max() + 1) * size
    pairs["downwind"] = pairs["square"][0], float(reach)
    return dict(
        kept=float(gas[mask].sum() / gas.sum()),
        pixels=int(mask.sum()),
        of=rates(pairs, one["wind"]),
    )


def ends(mask):
    """The two pixels of a mask that are farthest apart."""
    at = np.argwhere(mask).astype(float)
    corners = at[ConvexHull(at).vertices]
    far = np.hypot(*(corners[:, None] - corners[None]).transpose(2, 0, 1))
    return [corners[i].tolist() for i in np.unravel_index(far.argmax(), far.shape)]


def published(ground):
    """The published plumes that lie alone: our mass and lengths with their wind."""
    out = []
    plumes = json.loads((HERE / "fits/published.json").read_text())
    for p in plumes:
        at = p["row"], p["column"]
        way = distance(ground.clean.shape, at, ground.size)[0]
        mask = ground.outline & (way <= p["fetch"])
        mass = float(ground.reading[mask].sum() * ground.kg)
        out.append(
            dict(
                name=p["name"],
                rate=p["rate"],
                spread=p["spread"],
                ours=HOUR * p["wind"] * mass / p["fetch"],
                mass=mass,
                theirs=p["mass"],
                fetch=p["fetch"],
                wind=p["wind"],
                minutes=p["mass"] / p["rate"] * 60,
                again=HOUR * p["wind"] * p["mass"] / p["fetch"],
            )
        )
    return out


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    gas, reading = station(ground, plumes)
    mask = draw_mask(reading, ground)
    rows = slice(*MASK["station"]["rows"])
    size = ground.size
    every = np.array(
        [
            so_far(MASK["station"]["rate"] * g, ground.kg, size)
            for g in plumes.shown["station"]
        ]
    )
    sizes = leaks()
    found = winds_that_fit(plumes, ground, sizes)
    strong = sizes > CONFIG["strong"]
    lengths = {}
    for n, rows_ in found.items():
        effective = rows_[:, 0]
        ok = np.isfinite(effective)
        # the rate with the wind at 10 m, over the true one
        ratio = plumes.wind / effective
        factor = float(np.median(ratio[ok]))
        lengths[n] = dict(
            plain=spread(ratio[ok]),
            one=spread(ratio[ok] / factor),
            strong=spread(ratio[ok & strong] / np.median(ratio[ok & strong])),
            weak=spread(ratio[ok & ~strong] / np.median(ratio[ok & ~strong])),
            calm=spread(ratio[ok & (plumes.wind < WIND)]),
            windy=spread(ratio[ok & (plumes.wind >= WIND)]),
        )
    save(
        "mass",
        dict(
            wind=WIND,
            rate=MASK["station"]["rate"],
            distance=((np.arange(every.shape[1]) + 1) * size).tolist(),
            mine=so_far(gas, ground.kg, size).tolist(),
            mask=so_far(np.where(mask, reading, 0), ground.kg, size).tolist(),
            middle=every.mean(0).tolist(),
            low=np.quantile(every, 0.1, axis=0).tolist(),
            high=np.quantile(every, 0.9, axis=0).tolist(),
            station=rates(mass_and_length(reading, mask, ground), WIND),
            outline=mask[rows].astype(int).tolist(),
            ends=[[r - rows.start, c] for r, c in ends(mask)],
            smooth=smooth(ground),
            lengths=lengths,
            found=int(np.isfinite(found["square"][:, 0]).sum()),
            published=published(ground),
        ),
    )
