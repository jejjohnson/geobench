"""The depth of the North Pacific, and the deep-ocean recorders of the tsunami of 29 July 2025. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

Two public sources, no login: ETOPO1 from the ERDDAP server of NOAA CoastWatch, and the archive of DART records of
NOAA's NCEI, which has a file for each recorder, with the tide already taken off.
"""

import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
DEPTHS = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo360.nc"
RECORDERS = "https://www.ngdc.noaa.gov/hazard/data/DART/20250729_kamchatka"
MISSING = 9000.0  # m, and more


def record(name):
    """Hours after the earthquake, and the height of the water without the tide [cm]."""
    text = download(f"{RECORDERS}/{name}").decode()
    table = np.array(
        [
            line.split()[:10]
            for line in text.splitlines()
            if line.strip() and line[0] != "#"
        ],
        float,
    )
    year, month, day, hour, minute, second = CONFIG["earthquake"]
    start = datetime(year, month, day, hour, minute, second)
    after = (
        table[:, 0] - (start - datetime(year, 1, 1)).total_seconds() / 86400 - 1
    ) * 24
    kept = (
        (table[:, 7] < MISSING)
        & (after > CONFIG["hours"][0])
        & (after < CONFIG["hours"][1])
    )
    return after[kept], 100 * table[kept, 9]


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    ask = "altitude" + "".join(
        f"[({low}):{CONFIG['stride']}:({high})]"
        for low, high in (CONFIG["lat"], CONFIG["lon"])
    )
    (HERE / "data/etopo.nc").write_bytes(
        download(f"{DEPTHS}?{urllib.parse.quote(ask, safe='():')}")
    )
    files = sorted(
        set(
            re.findall(
                r'href="(dart(\d{5})[^"]*\.txt)"', download(f"{RECORDERS}/").decode()
            )
        )
    )
    places = {
        row[:5]: [
            float(v) for v in re.findall(r"\t\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)", row)[0]
        ]
        for row in download(f"{RECORDERS}/DART_deployment_coord.txt")
        .decode()
        .splitlines()
        if row[:5].isdigit()
    }
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(record, [name for name, _ in files]))
    kept = {
        "station": np.array([s for _, s in files]),
        "place": np.array([places[s] for _, s in files]),
    }
    for (_, station), (after, height) in zip(files, records, strict=True):
        kept[f"hours_{station}"], kept[f"height_{station}"] = (
            after,
            height.astype(np.float32),
        )
    np.savez_compressed(HERE / "data/recorders.npz", **kept)
    print(len(files), "recorders,", sum(len(r[0]) for r in records), "readings")
