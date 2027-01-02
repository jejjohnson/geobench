"""The shapes of plumes over landfills that GHGSat's satellites saw, in numbers.

Not a stage: it reads the pictures of Dogniaux et al. (Zenodo, CC BY-NC-SA 4.0) and writes
`data/landfills.npz`, which `data.dvc` holds: for each plume the gas, its middle and its
width in steps along its way, and no picture."""

import csv
import io
import urllib.request
import zipfile
from hashlib import md5
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def file(name, code):
    """One file of the record, read once and kept in `raw/`."""
    path = HERE / "raw" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(
            f"{CONFIG['from']}/{name}/content", timeout=300
        ) as got:
            path.write_bytes(got.read())
    found = path.read_bytes()
    if md5(found).hexdigest() != code:
        raise ValueError(f"{path} isn't the file that we used")
    return found


def places(text, crs):
    """The sources that a person pinned on the picture   [m, east and north]."""
    pins = [[float(v) for v in p.split(";")] for p in text.strip("()").split("//")]
    lat, lon = zip(*pins, strict=True)
    return np.array(transform("EPSG:4326", crs, lon, lat)).T


def moments(gas, along, across):
    """The gas, its middle and its width in each step along the way."""
    edges = np.arange(*CONFIG["steps"])
    step = np.searchsorted(edges, along, side="right") - 1
    good = (step >= 0) & (step < len(edges) - 1)
    total = lambda v: np.bincount(step[good], v[good], len(edges) - 1)
    mass, count = total(gas), total(np.ones_like(gas))
    with np.errstate(all="ignore"):
        middle = total(gas * across) / mass
        wide = np.sqrt(np.maximum(total(gas * across**2) / mass - middle**2, 0))
    thin = (count < CONFIG["fewest"]) | (mass <= 0)
    return mass, np.where(thin, np.nan, middle), np.where(thin, np.nan, wide), count


def shape(picture, row):
    """One plume, along the line from its source to the middle of its gas."""
    with rasterio.open(io.BytesIO(picture)) as f:
        gas, grid, crs, pixel = (
            np.nan_to_num(f.read(1)).astype(float),
            f.transform,
            f.crs,
            f.res[0],
        )
    pins = places(row["manually_pinned_sources"], crs)
    i, j = np.nonzero(gas)
    gas = gas[i, j]
    x, y = np.array(grid * (j + 0.5, i + 0.5)) - pins.mean(0)[:, None]
    way = np.array([(gas * x).sum(), (gas * y).sum()])
    way /= np.hypot(*way)
    along, across = x * way[0] + y * way[1], y * way[0] - x * way[1]
    mass, middle, wide, count = moments(gas, along, across)
    return dict(
        pins=len(pins),
        apart=np.hypot(*(pins[0] - pins[-1])),
        pixel=pixel,
        area=len(gas) * pixel**2,
        gas=mass,
        middle=middle,
        wide=wide,
        count=count,
    )


if __name__ == "__main__":
    rows = list(
        csv.DictReader(
            io.StringIO(file("GHGSat_detected_plumes.csv", CONFIG["table"]).decode())
        )
    )
    # no plume was seen, or nobody pinned its source
    rows = [
        r
        for r in rows
        if r["plume_tif_file_name"] and "(" in r["manually_pinned_sources"]
    ]
    rows = [r for r in rows if "-999" not in r["manually_pinned_sources"]]
    pictures = zipfile.ZipFile(
        io.BytesIO(file("Plume_rasters.zip", CONFIG["pictures"]))
    )
    made = [
        shape(pictures.read(f"Plume_rasters/{r['plume_tif_file_name']}"), r)
        for r in rows
    ]
    out = {k: np.array([m[k] for m in made]) for k in made[0]}
    number = dict(
        rate="Q_t_per_hr",
        error="Q_error_t_per_hr",
        wind="wind_speed_m_per_s",
        held="IME_kg",
    )
    out |= {
        k: np.array([float(r[n] or "nan") for r in rows]) for k, n in number.items()
    }
    out |= dict(
        site=np.array([int(r["site_ID"]) for r in rows]),
        date=np.array([r["date"] for r in rows]),
    )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/landfills.npz", **out)
    print(len(rows), np.bincount(out["pins"]))
