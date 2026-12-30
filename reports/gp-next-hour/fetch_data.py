"""Sunshine at four stations, every five minutes of a year. Run by hand: the result is `data/sun.npz`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

One public source, no login: the U.S. Climate Reference Network of NOAA's NCEI, a file of 14 MB for each station.
"""

import urllib.request
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
ARCHIVE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01"


def sine_of_height(lat, lon, days):
    """The sine of the sun's height, for days (with a fraction) since the new year in UTC, by Spencer's series."""
    turn = 2 * np.pi * days / 366
    waves = np.stack(
        [
            np.ones_like(turn),
            np.cos(turn),
            np.sin(turn),
            np.cos(2 * turn),
            np.sin(2 * turn),
        ]
    )
    declination = np.array([0.006918, -0.399912, 0.070257, -0.006758, 0.000907]) @ waves
    minutes = 229.18 * (
        np.array([0.000075, 0.001868, -0.032077, -0.014615, -0.040849]) @ waves
    )
    hour = np.radians(360 * (days % 1) - 180 + lon + minutes / 4)
    return np.sin(np.radians(lat)) * np.sin(declination) + np.cos(
        np.radians(lat)
    ) * np.cos(declination) * np.cos(hour)


if __name__ == "__main__":
    kept, (most, haze) = {}, CONFIG["haze"]
    for name in CONFIG["stations"]:
        url = f"{ARCHIVE}/{CONFIG['year']}/CRNS0101-05-{CONFIG['year']}-{name}.txt"
        rows = [
            line.split()
            for line in urllib.request.urlopen(url, timeout=300)
            .read()
            .decode()
            .splitlines()
        ]
        date, clock, lon, lat, watts, flag = (
            np.array([r[k] for r in rows], float) for k in (1, 2, 6, 7, 10, 11)
        )
        day = np.array(
            [
                np.datetime64(
                    f"{int(d) // 10000}-{int(d) // 100 % 100:02d}-{int(d) % 100:02d}"
                )
                for d in date
            ]
        ) - np.datetime64(f"{CONFIG['year']}-01-01")
        minute = (
            1440 * day.astype(int) + 60 * (clock // 100) + clock % 100
        )  # at the end of the five minutes
        sine = sine_of_height(lat[0], lon[0], (minute - 2.5) / 1440)
        good = (sine > CONFIG["lowest"]) & (flag == 0) & (watts > -1)
        clear = np.full(len(rows), np.nan)
        clear[good] = np.maximum(watts[good], 0) / (
            most * sine[good] * np.exp(-haze / sine[good])
        )
        assert np.array_equal(np.diff(minute), np.full(len(rows) - 1, 5))
        kept[name] = np.where(good, np.round(1000 * np.nan_to_num(clear)), -1).astype(
            np.int16
        )
        kept[f"{name}_first"], kept[f"{name}_place"] = (
            minute[0],
            np.array([lat[0], lon[0]]),
        )
        print(
            name,
            good.sum(),
            "readings, typical clearness",
            np.nanmedian(clear).round(2),
        )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/sun.npz", **kept)
