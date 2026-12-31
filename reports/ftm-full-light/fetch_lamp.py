"""A piece of the desert seen from above the air on every clear day of a year, with the
water that stood in the air. Not a stage: `data.dvc` holds what it wrote."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen

import rasterio
from air import HERE
from rasterio.warp import transform
from rasterio.windows import Window

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BELOW, ABOVE = CONFIG["below"], CONFIG["above"]


def read(url, step=1):
    """The mean of the piece of desert in a picture, and how even it is."""
    latitude, longitude = CONFIG["corner"]
    down, across = (n * step for n in CONFIG["size"])
    with rasterio.open(url) as f:
        x, y = transform("EPSG:4326", f.crs, [longitude], [latitude])
        row, column = f.index(x[0], y[0])
        piece = f.read(1, window=Window(column, row, across, down)).astype(float)
    return float(piece.mean()), float(piece.std())


def get(url):
    return urlopen(url, timeout=60).read().decode()


def day(folder):
    """One pass, or None if the sky was not clear or the archive misses a file."""
    name = folder.rstrip("/").split("/")[-1]
    try:
        about = json.loads(get(f"{BELOW['host']}/{folder}{name}.json"))["properties"]
        if about["eo:cloud_cover"] > CONFIG["clouds"]:
            return None
        product = about["s2:product_uri"]  # S2A_MSIL2A_<taken>_N…_R065_…
        craft, _, taken, _, orbit = product.split("_")[:5]
        listing = json.loads(
            get(
                f"{ABOVE['list']}?prefix={ABOVE['tile']}/{craft}_MSIL1C_{taken}&fields=items(name)"
            )
        )
        files = [i["name"] for i in listing.get("items", [])]
        band = {
            b: next(f for f in files if f.endswith(f"_{b}.jp2") and "IMG_DATA" in f)
            for b in ("B11", "B12")
        }
        angles = get(
            f"{ABOVE['host']}/{next(f for f in files if f.endswith('MTD_TL.xml'))}"
        )
        sun = float(
            re.search(r"<Mean_Sun_Angle>\s*<ZENITH_ANGLE[^>]*>([\d.]+)", angles)[1]
        )
        view = float(
            re.search(
                r'<Mean_Viewing_Incidence_Angle bandId="12">\s*'
                r"<ZENITH_ANGLE[^>]*>([\d.]+)",
                angles,
            )[1]
        )
        row = dict(
            day=about["datetime"][:10], craft=craft, orbit=orbit, sun=sun, view=view
        )
        for b, f in band.items():
            mean, spread = read(f"/vsicurl/{ABOVE['host']}/{f}")
            row[b] = (mean + CONFIG["offset"]) * CONFIG["scale"]
            row[f"{b}_spread"] = spread * CONFIG["scale"]
            row[f"{b}_ground"] = (
                read(f"/vsicurl/{BELOW['host']}/{folder}{b}.tif")[0] * CONFIG["scale"]
            )  # what ESA makes of it
        # the water is on a grid that is twice as fine
        row["water"] = (
            read(f"/vsicurl/{BELOW['host']}/{folder}WVP.tif", 2)[0] * CONFIG["water"]
        )
        row["haze"] = (
            read(f"/vsicurl/{BELOW['host']}/{folder}B02.tif", 2)[0] * CONFIG["scale"]
        )
        return (
            row if row["water"] > 0 else None
        )  # one file of 29 June came without its water
    except (StopIteration, KeyError, HTTPError) as error:
        if isinstance(error, HTTPError) and error.code != 404:
            raise  # a server that is down isn't a cloudy day
        print(name, type(error).__name__, error, flush=True)
        return None


if __name__ == "__main__":
    os.environ |= {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "3",
    }
    folders = []
    for month in CONFIG["months"]:
        text = get(
            f"{BELOW['host']}/?list-type=2&delimiter=/&prefix={BELOW['tile']}/{CONFIG['year']}/{month}/"
        )
        folders += re.findall(r"<Prefix>([^<]+_L2A/)</Prefix>", text)
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        rows = sorted((r for r in pool.map(day, folders) if r), key=lambda r: r["day"])
    (HERE / "data/lamp.json").write_text(json.dumps(rows, indent=1))
    print(len(folders), "passes,", len(rows), "clear")
