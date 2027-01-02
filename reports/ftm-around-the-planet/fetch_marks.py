"""What was measured: flasks on the ground, flasks from a plane that flew from pole to
pole, the age of the air up high, and a year of a satellite. It isn't a stage.

Run as

    uv run python fetch_marks.py
"""

import io
import json
import re
import urllib.error
import urllib.parse
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).resolve().parent
LAT = np.array([-90, *np.arange(-88, 90, 4), 90.0])


def grab(url):
    """The bytes behind an address."""
    try:
        return download(url, tries=8)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return b""  # a site without a file of monthly means
        raise


def rows(text, width):
    """The rows of one of NOAA's text files, as words."""
    lines = (line.split() for line in text.decode(errors="replace").splitlines())
    return [w for w in lines if len(w) >= width and w[0] != "#" and w[1].isdigit()]


def stations():
    """Methane and sulphur hexafluoride by station and month, with the place."""
    c = CONFIG["flasks"]
    sites = pd.read_csv(io.BytesIO(grab(c["methane"] + c["list"])))
    sites = sites.set_index(sites.site_code.str.lower())

    def one(job):
        gas, site, url = job
        place = sites.loc[site]
        return [
            (gas, site, place.latitude, place.longitude, place.elevation_m, *w[1:4])
            for w in rows(grab(url), 4)
            if int(w[1]) >= c["from"]
        ]

    jobs = [
        ("ch4", s, c["methane"] + c["month"].format(gas="ch4", site=s))
        for s in sites.index
    ]
    jobs += [
        ("sf6", s, c["others"] + c["month_others"].format(gas="sf6", site=s))
        for s in c["sf6"]
    ]
    with ThreadPoolExecutor(12) as pool:
        table = pd.DataFrame(
            [row for rows in pool.map(one, jobs) for row in rows],
            columns=["gas", "site", "lat", "lon", "high", "year", "month", "value"],
        )
    table.to_csv(HERE / "data/stations.csv", index=False)


def plane():
    """Methane along the flights of HIPPO, 2009 to 2011."""
    file = netCDF4.Dataset("plane", memory=grab(CONFIG["plane"]))
    take = ["time_decimal", "latitude", "longitude", "altitude", "value"]
    table = pd.DataFrame({k: np.asarray(file[k][:]) for k in take}).round(4)
    table.columns = ["year", "lat", "lon", "high", "value"]
    table.to_csv(HERE / "data/plane.csv", index=False)


def age():
    """The age of the air up high, from sulphur hexafluoride and carbon dioxide."""
    pack = zipfile.ZipFile(io.BytesIO(grab(CONFIG["age"]["url"])))
    out = []
    for kind, name in CONFIG["age"]["files"].items():
        file = netCDF4.Dataset(kind, memory=pack.read(name))
        lat, high = np.asarray(file["lat"][:]), np.asarray(file["Altitude"][:])
        for gas in ("SF6_corr", "CO2"):
            value = np.ma.filled(file[f"Mean_Age_{gas}"][:].astype(float), np.nan)
            count = np.ma.filled(file[f"Count_{gas.split('_')[0]}"][:].astype(float), 0)
            good = np.isfinite(value) & (count > 0) & (np.abs(value) < 20)
            total = (count * good).sum(-1)
            mean = np.nansum(np.where(good, value * count, 0), -1) / np.maximum(
                total, 1
            )
            for j, k in np.argwhere(total > 0):
                out.append((kind, gas, lat[j], high[k], mean[j, k], total[j, k]))
    pd.DataFrame(out, columns=["kind", "gas", "lat", "high", "years", "count"]).round(
        3
    ).to_csv(HERE / "data/age.csv", index=False)


def coast():
    """The coasts of the world, for the maps: lists of places [0.1 degrees]."""
    lines = json.loads(grab(CONFIG["coast"]))["features"]
    lines = [np.array(f["geometry"]["coordinates"]) for f in lines]
    lines = [np.round(10 * xy).astype(int).tolist() for xy in lines if len(xy) > 5]
    (HERE / "data/coast.json").write_text(json.dumps(lines))


def orbit(key):
    """One orbit of the satellite: a row for each of our boxes that it saw."""
    c = CONFIG["satellite"]
    file = netCDF4.Dataset("orbit", memory=grab(c["bucket"] + key))
    get = lambda name: np.ma.filled(file[name][:].astype(float), np.nan)
    ground = np.asarray(file["surface_classification"][:]).astype(int) & 3
    good = (np.asarray(file["qa_value"][:]) >= c["quality"]) & (ground != 3)
    good &= ~((ground == 2) & (get("chi_square_SWIR") > c["coast"]))
    good &= np.isfinite(get("methane_mixing_ratio_blended"))
    good &= np.abs(get("latitude")) < c["within"]
    if not good.any():
        return np.zeros((0, 44), np.float32)
    lat, lon = get("latitude")[good], get("longitude")[good]
    row = np.searchsorted(LAT, lat, "right") - 1
    column = np.floor((lon + 182.5) / 5).astype(int) % 72
    light, dry = get("methane_profile_apriori")[good], get("dry_air_subcolumns")[good]
    many = np.column_stack(
        [
            get("methane_mixing_ratio_blended")[good],
            get("methane_mixing_ratio_bias_corrected")[good],
            get("methane_mixing_ratio_precision")[good],
            get("surface_pressure")[good] / 100,
            get("surface_albedo_SWIR")[good],
            get("column_averaging_kernel")[good],
            light / dry * 1e9,  # ppb
            dry / dry.sum(1, keepdims=True),
        ]
    )
    box, where, count = np.unique(
        row * 72 + column, return_inverse=True, return_counts=True
    )
    sums = np.zeros((len(box), many.shape[1]))
    np.add.at(sums, where, many)
    date = re.search(r"CH4____(\d{4})(\d\d)(\d\d)", key).groups()
    day = (pd.Timestamp("-".join(date)) - pd.Timestamp(f"{c['year']}-01-01")).days
    head = np.column_stack([np.full(len(box), day), box, count])
    return np.column_stack([head, sums / count[:, None]]).astype(np.float32)


def satellite():
    """A year of TROPOMI, corrected with GOSAT, as means over each box and day."""
    c = CONFIG["satellite"]
    keys = []
    for month in range(1, 13):
        ask, token = f"?list-type=2&prefix=data/{c['year']}-{month:02d}/", ""
        while True:
            page = grab(c["bucket"] + ask + token).decode()
            keys += re.findall(r"<Key>([^<]*\.nc)</Key>", page)
            more = re.search(r"<NextContinuationToken>([^<]*)<", page)
            if not more:
                break
            token = "&continuation-token=" + urllib.parse.quote(more.group(1), safe="")
    with ProcessPoolExecutor(c["workers"], max_tasks_per_child=40) as pool:
        table = np.concatenate(list(pool.map(orbit, keys, chunksize=8)))
    day, box, count = table[:, 0], table[:, 1], table[:, 2:3]
    both, where = np.unique(day * 10000 + box, return_inverse=True)  # orbits of one day
    total = np.zeros((len(both), 1))
    sums = np.zeros((len(both), table.shape[1] - 3))
    np.add.at(total, where, count)
    np.add.at(sums, where, table[:, 3:] * count)
    mean = (sums / total).astype(np.float32)
    names = ["blended", "operational", "precision", "pressure", "albedo"]
    np.savez_compressed(
        HERE / "data/satellite.npz",
        day=(both // 10000).astype(np.int16),
        box=(both % 10000).astype(np.int16),
        count=total[:, 0].astype(np.int32),
        kernel=mean[:, 5:17],  # the top of the air first
        guess=mean[:, 17:29],
        weight=mean[:, 29:41],
        **{n: mean[:, i] for i, n in enumerate(names)},
    )


if __name__ == "__main__":
    stations()
    plane()
    age()
    coast()
    satellite()
