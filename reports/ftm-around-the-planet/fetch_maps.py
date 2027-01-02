"""What the ground lets out and takes in, a map a month and kind of source, on the boxes
of the wind; and the OH, the other losses and the first air. It isn't a stage.

Every file is in the open bucket of the GEOS-Chem project. Run as

    uv run python fetch_maps.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).resolve().parent
LAT = np.array([-90, *np.arange(-88, 90, 4), 90.0])
LON = np.arange(-182.5, 175, 5)
RADIUS = CONFIG["radius"]
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def grab(path):
    """One file, in memory, by variable."""
    return netCDF4.Dataset("file", memory=download(CONFIG["bucket"] + path, tries=6))


def overlap(inner, outer):
    """How much of each fine interval lies in each coarse one."""
    low = np.maximum(inner[None, :-1], outer[:-1, None])
    high = np.minimum(inner[None, 1:], outer[1:, None])
    return np.clip(high - low, 0, None)


def coarse(flux, lat):
    """A flux [kg/m2/s] on an even grid from 180 W, as kg/s in each of our boxes."""
    rows, columns = flux.shape[-2:]
    if lat[0] > lat[-1]:
        flux = flux[..., ::-1, :]
    south = np.sin(np.deg2rad(np.linspace(-90, 90, rows + 1)))
    up = overlap(south, np.sin(np.deg2rad(LAT)))
    west = np.linspace(-180, 180, columns + 1)
    edges = np.append(LON, 177.5)
    along = overlap(west, edges)
    along[0] += overlap(west, np.array([177.5, 180.0]))[0]  # round the date line
    return RADIUS**2 * (up @ np.nan_to_num(flux)) @ np.deg2rad(along).T


def months(path, name, scale=1.0, pick=None, each=None, last=False):
    """A source as twelve maps   [kg/s]."""
    file = grab(path)
    lat = np.asarray(file["lat"][:])
    data = file[name]
    data.set_auto_maskandscale(True)
    if pick is not None:
        flux = np.stack(
            [np.ma.filled(data[m, slice(*pick)], 0) for m in range(data.shape[0])]
        )
        out = coarse(flux.astype(float), lat)
    else:
        few = [data[-1]] if last else data
        out = np.stack([coarse(np.ma.filled(d, 0).astype(float), lat) for d in few])
    if each == "day":  # a map a day
        out = np.stack([p.mean(0) for p in np.split(out, np.cumsum(DAYS)[:-1])])
    return np.broadcast_to(out * scale, (*out.shape[:-3], 12, 46, 72)).astype(
        np.float32
    )


def chemistry():
    """OH, the loss above the weather, the first air and the area of each box."""
    layers = np.array(CONFIG["layers"])
    first = grab(CONFIG["first"])
    thick = np.asarray(first["Met_DELPDRY"][0], float)
    lump = lambda x: np.add.reduceat(x, layers[:-1], axis=-3)
    mean = lambda x: (lump(x * thick) / lump(thick)).astype(np.float32)
    oh = np.asarray(grab(CONFIG["oh"])["OH"][:], float)  # kg/m3
    losses = np.asarray(grab(CONFIG["above"])["CH4loss"][:], float)  # 1/s
    air = np.asarray(first["SpeciesRst_CH4"][0], float)
    return dict(
        oh=mean(oh * 1e-3 * CONFIG["avogadro"] / CONFIG["oh_mole"]),  # molecules/cm3
        above=mean(losses),
        first=mean(air * 1e9),  # ppb
        area=np.asarray(first["AREA"][:], float),
    )


def sharp(path, name):
    """The strongest pixels of a map before it is added up: where, and Tg a year."""
    file = grab(path)
    lat, lon = (np.asarray(file[k][:], float) for k in ("lat", "lon"))
    flux = np.ma.filled(file[name][:], 0).astype(float).mean(0)  # kg/m2/s
    step = np.deg2rad(abs(lat[1] - lat[0])) * np.deg2rad(lon[1] - lon[0])
    size = RADIUS**2 * step * np.cos(np.deg2rad(lat))[:, None]
    each = (flux * size * 365 * 86400e-9).ravel()
    best = np.argsort(each)[::-1][: CONFIG["sharpest"]["keep"]]
    row, column = np.unravel_index(best, flux.shape)
    return dict(
        total=each.sum(),
        pixels=np.stack([lat[row], lon[column], each[best]], 1).round(2).tolist(),
    )


def main():
    jobs = {}
    with ProcessPoolExecutor(CONFIG["workers"], max_tasks_per_child=1) as pool:
        for name, job in CONFIG["maps"].items():
            jobs[name] = [
                pool.submit(
                    months,
                    job["file"].format(part=part),
                    job["variable"],
                    job.get("scale", 1.0),
                    job.get("pick"),
                    job.get("each"),
                    job.get("last", False),
                )
                for part in job.get("parts", [""])
            ]
        other = pool.submit(chemistry)
        edgar = CONFIG["maps"]["cattle"]
        top = {
            part: pool.submit(sharp, edgar["file"].format(part=part), edgar["variable"])
            for part in CONFIG["sharpest"]["parts"]
        }
        (HERE / "data/pixels.json").write_text(
            json.dumps({k: v.result() for k, v in top.items()})
        )
        maps = {k: sum(f.result() for f in v) for k, v in jobs.items()}
    np.savez_compressed(
        HERE / "data/maps.npz", lat=LAT, lon=LON, **maps, **other.result()
    )


if __name__ == "__main__":
    main()
