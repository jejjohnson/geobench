"""Five moonless nights over the Permian in light and heat, on a grid of degrees, in
`lights.npz`."""

import io
import re
from urllib.parse import urlencode

import h5py
import numpy as np
from fields import HERE
from scipy.spatial import cKDTree

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
# folder, start of the file's name, and the group of the numbers that we want
LIGHT = ("VIIRS-DNB-SDR", "SVDNB", "All_Data/VIIRS-DNB-SDR_All")
LIGHT_AT = ("VIIRS-DNB-GEO", "GDNBO", "All_Data/VIIRS-DNB-GEO_All")
HEAT_4 = ("VIIRS-I4-SDR", "SVI04", "All_Data/VIIRS-I4-SDR_All")
HEAT_5 = ("VIIRS-I5-SDR", "SVI05", "All_Data/VIIRS-I5-SDR_All")
HEAT_AT = ("VIIRS-IMG-GEO-TC", "GITCO", "All_Data/VIIRS-IMG-GEO-TC_All")


def granule(night, kind):
    """One file of the archive, open, and its group of numbers."""
    folder, name, group = kind
    day = f"{night[:4]}/{night[4:6]}/{night[6:]}"
    start = f"{folder}/{day}/{name}_j01_d{night}_{CONFIG['nights'][night]}"
    asked = {"list-type": 2, "prefix": start}
    listing = download(f"{CONFIG['archive']}?{urlencode(asked)}").decode()
    key = next(k for k in re.findall(r"<Key>([^<]*)", listing) if k[-3:] == ".h5")
    whole = download(f"{CONFIG['archive']}/{key}")
    return h5py.File(io.BytesIO(whole))[group]


def temperature(group):
    """Brightness temperature (K), from whole numbers and the file's own line."""
    raw, line = group["BrightnessTemperature"][:], group["BrightnessTemperatureFactors"]
    if raw.dtype.kind == "f":
        return np.where(raw > 0, raw, np.nan)
    return np.where(raw < 65528, raw * line[0] + line[1], np.nan)


def gridded(values, at):
    """The pixel nearest to each cell that has all `values`, the first row in the
    north."""
    west, south, east, north = CONFIG["box"]
    step = CONFIG["step"]
    # where the line of sight meets the ground, and not the sea level below it
    names = ("Latitude_TC", "Longitude_TC")
    lat, lon = (at[k if k in at else k[:-3]][:] for k in names)
    near = np.isfinite(values).all(0)  # rows that the satellite leaves out at the edge
    near &= (abs(lat - (south + north) / 2) < 1.5) & (abs(lon - (west + east) / 2) < 2)
    turn = np.cos(np.radians((south + north) / 2))
    tree = cKDTree(np.stack([lat[near], lon[near] * turn], 1))
    rows = north - step * (np.arange(round((north - south) / step)) + 0.5)
    columns = west + step * (np.arange(round((east - west) / step)) + 0.5)
    cells = np.stack(np.meshgrid(rows, columns * turn, indexing="ij"), -1)
    far, which = tree.query(cells)
    return [np.where(far < CONFIG["far"], v[near][which], np.nan) for v in values]


if __name__ == "__main__":
    out = {"light": [], "warm": [], "air": []}
    for night in CONFIG["nights"]:
        light = granule(night, LIGHT)["Radiance"][:] * 1e9  # nW cm-2 sr-1
        light = np.where(light > -100, light, np.nan)  # fill values are below
        out["light"] += gridded([light], granule(night, LIGHT_AT))
        both = [temperature(granule(night, k)) for k in (HEAT_4, HEAT_5)]
        warm, air = gridded(both, granule(night, HEAT_AT))
        out["warm"].append(warm)
        out["air"].append(air)
        print(
            night,
            *(np.nanpercentile(out[k][-1], [1, 50, 99, 100]).round(1) for k in out),
            flush=True,
        )
    np.savez_compressed(
        HERE / "lights.npz", **{k: np.array(v, "float32") for k, v in out.items()}
    )
