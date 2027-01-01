"""The numbers of 19.3: the flux through lines across a plume."""

import json
import sys

import numpy as np
from balance import (
    HERE,
    LEARN,
    SOURCE,
    Ground,
    Plumes,
    draw_mask,
    leaks,
    own_outline,
    published_mask,
    readings,
    save,
    spread,
    through_lines,
)
from fit_mask import CONFIG as MASK, station
from fit_mass import HOUR, WIND
from geoarray import GeoArray
from plumax.geo import CrossSectionalFlux
from rasterio import Affine

from geobench.tutorials.settings import read_settings


sys.path.append(str(HERE.parent / "ftm-matched-filter"))
from scene import read_scene


CONFIG = read_settings(__file__)


def on_map(values, size):
    """A picture with its pixels in metres, as plumax wants it."""
    step = Affine(size, 0, 0, 0, -size, 0)
    return GeoArray(
        values, transform=step, crs="EPSG:32637", fill_value=None, dims=("y", "x")
    )


def flux(reading, mask, ground, source, wind, turn, lines, every):
    """kg/h through lines across a wind that blows `turn` degrees to the right of east
    on the picture, and how far they are from the source."""
    turn = np.deg2rad(turn)
    at = (source[1] + 0.5) * ground.size, -(source[0] + 0.5) * ground.size
    out = CrossSectionalFlux(
        source=at,
        wind_u=float(wind * np.cos(turn)),
        wind_v=float(-wind * np.sin(turn)),
        n_transects=lines,
        transect_spacing_m=every,
    )(on_map(reading * ground.unit, ground.size), on_map(mask, ground.size))
    return out["distance_m"].to_numpy(), out["flux_kg_s"].to_numpy() * HOUR


def turned(ground, plumes, sizes):
    """What a wrong direction of the wind does to the mean over the lines that meet the
    mask, and to the mean over all of them."""
    rule = CONFIG["turn"]
    out = {t: [] for t in CONFIG["turned"]}
    every = {t: [] for t in out}
    some = np.flatnonzero(sizes > rule["least"])[: rule["plumes"]]
    for i, (_, reading) in enumerate(readings(plumes, ground, sizes)):
        if i not in some:
            continue
        mask = draw_mask(reading, ground)
        for t in out:
            _, through = flux(
                reading,
                mask,
                ground,
                SOURCE,
                plumes.wind[i],
                t,
                rule["lines"],
                rule["every"],
            )
            out[t].append(through[through > 0].mean() / sizes[i])
            every[t].append(through.mean() / sizes[i])
    over = lambda q, t: np.array(q[t]) / q[CONFIG["turned"][0]]
    return [
        dict(turn=t, all=float(np.median(over(every, t)))) | spread(over(out, t))
        for t in out
    ]


def real(ground):
    """Lines across published plumes, with the published wind."""
    rule, out = CONFIG["real"], []
    for p in json.loads((HERE / "fits/published.json").read_text()):
        if p["name"] not in rule["names"]:
            continue
        at, box = (p["row"], p["column"]), rule["box"]
        r, c = max(at[0] - box, 0), max(at[1] - box, 0)
        piece = slice(r, at[0] + box), slice(c, at[1] + box)
        here = at[0] - r, at[1] - c
        mask = own_outline(ground, p)[piece]
        way = p["from"] - 270  # from the west is to the right, 0
        far, through = flux(
            ground.reading[piece],
            mask,
            ground,
            here,
            p["wind"],
            way + tilt(),
            rule["lines"],
            rule["every"],
        )
        inside = far <= p["fetch"]
        # the gas upwind of the first line, which no line counts
        angle = np.deg2rad(way + tilt())
        rows, columns = np.indices(mask.shape)
        along = (columns - here[1]) * np.cos(angle) + (rows - here[0]) * np.sin(angle)
        kg, within = ground.reading[piece], published_mask(ground, p)[piece]
        missed = within & (along * ground.size < rule["every"] / 2)
        out.append(
            dict(
                name=p["name"],
                distance=far.tolist(),
                flux=through.tolist(),
                mean=float(through[inside].mean()),
                later=float(through[inside & (far >= CONFIG["from"])].mean()),
                missed=float(kg[missed].sum() / kg[within].sum()),
                scatter=float(through[inside].std() / through[inside].mean()),
                rate=p["rate"],
                spread=p["spread"],
                fetch=p["fetch"],
            )
        )
    return out


def tilt():
    """How many degrees the rows of the scene are turned to the right of east."""
    data = read_scene("desert", 2110, 2120)
    north = float(data.latitude[0, -1] - data.latitude[0, 0])
    east = float(data.longitude[0, -1] - data.longitude[0, 0])
    east *= np.cos(np.deg2rad(float(data.latitude.mean())))
    return float(np.rad2deg(np.arctan2(north, east)))


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    gas, reading = station(ground, plumes)
    mask = draw_mask(reading, ground)
    size, rate = ground.size, MASK["station"]["rate"]
    way = (np.arange(gas.shape[1]) - SOURCE[1]) * size
    sizes = leaks()
    # every plume without noise or mask: U10 over the speed at which its gas moves on
    every = np.ones(gas.shape, bool)
    share = np.array([through_lines(g, every, ground) for g in plumes.gas])
    share *= plumes.wind[:, None] * HOUR  # of the leak
    lines = (way >= CONFIG["from"]) & (way <= CONFIG["to"])
    part = share[:, lines]
    spans = []
    for span in CONFIG["spans"]:
        n = max(round(span / size), 1)
        kernel = np.ones(n) / n
        mean = np.array([np.convolve(p, kernel, "valid") for p in part])
        spans.append(dict(span=span, off=float((mean / mean.mean(0)).std(0).mean())))
    rest = part / part.mean(0) - 1
    apart = []
    for d in CONFIG["apart"]:
        n = round(d / size)
        pairs = (rest[:, n:] * rest[:, : rest.shape[1] - n]).mean()
        apart.append(dict(apart=d, alike=float(pairs / (rest**2).mean())))
    # the noise alone: a strip as wide as the mask, on clean ground
    wide = int(np.median(mask.sum(0)[mask.any(0)]))
    rng = np.random.default_rng(MASK["station"]["seed"])
    strips = [
        ground.piece(rng, (wide, 1)).sum() * ground.kg / size * WIND * HOUR
        for _ in range(CONFIG["strips"])
    ]
    save(
        "lines",
        dict(
            distance=way.tolist(),
            wind=WIND,
            rate=rate,
            true=(through_lines(gas, every, ground) * WIND * HOUR).tolist(),
            read=(through_lines(reading, mask, ground) * WIND * HOUR).tolist(),
            middle=share.mean(0).tolist(),
            # the same from the plumes that fit the wind in 19.4
            learned=share[LEARN].mean(0).tolist(),
            low=np.quantile(share, 0.1, axis=0).tolist(),
            high=np.quantile(share, 0.9, axis=0).tolist(),
            # the mean over the longest stretch, over the leak
            level=float(part.mean()),
            wrong=float(np.sqrt(((part.mean(1) - 1) ** 2).mean())),
            single=float(part.std(0).mean() / part.mean()),
            spans=spans,
            apart=apart,
            noise=dict(pixels=wide, flux=float(np.std(strips))),
            turned=turned(ground, plumes, sizes),
            real=real(ground),
            tilt=tilt(),
        ),
    )
