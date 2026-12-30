"""Every Argo profile off Argentina, Uruguay and southern Brazil, and the sea level above it. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with netCDF4,numpy,pandas,numcodecs,matplotlib,pyyaml python fetch_data.py

Three public sources, no login:

- the profiles of 2010 to 2024 in the box 60 to 46° W and 45 to 33° S, from the Argo store on AWS: the temperature at
  400 dbar (about 400 m), the first profile of each cycle, on the way up, and only readings that Argo calls good;
- the daily map of the sea level above the geoid from all altimeters, every 0.125° (Copernicus Marine,
  SEALEVEL_GLO_PHY_L4_MY_008_047), read at the place and day of each profile, and as whole maps of a few days;
- the depth of the sea floor, from the open Terrain Tiles on AWS.
"""

import gzip
import io
import json
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pandas as pd
from matplotlib.image import imread

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
ARGO = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub"
LEVEL = "https://s3.waw3-1.cloudferro.com/mdl-arco-geo-045/arco/SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/geoChunked.zarr"
FLOOR = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)  # degrees
EPOCH, START, END = (
    np.datetime64(d) for d in ("1950-01-01", "2010-01-01", "2025-01-01")
)
DEEP, NEAR = (
    CONFIG["deep"],
    CONFIG["near"],
)  # dbar: the level, and how close the readings above and below have to be
MAPS = tuple(np.datetime64(d) for d in CONFIG["maps"])  # fixed before any fit
LEVEL_START = np.datetime64("1993-01-01")


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            continue
    raise OSError(url)


def one_float(path):
    """One row per cycle of a float: when, where, and the temperature at `DEEP`."""
    number = path.split("/")[1]
    try:
        raw = get(f"{ARGO}/dac/{path}/{number}_prof.nc")
    except urllib.error.HTTPError:
        return []
    rows = []
    with netCDF4.Dataset("memory", memory=raw) as f:
        text = lambda n: np.ma.filled(f[n][:], b" ").astype("S1").astype(str)
        numbers = lambda n: np.ma.filled(f[n][:].astype(float), np.nan)
        cycle, day, lat, lon = (
            numbers(n) for n in ("CYCLE_NUMBER", "JULD", "LATITUDE", "LONGITUDE")
        )
        way, where, when, mode = (
            text(n) for n in ("DIRECTION", "POSITION_QC", "JULD_QC", "DATA_MODE")
        )
        plain, best = (
            (numbers(p), numbers(t), text(p + "_QC"), text(t + "_QC"))
            for p, t in (("PRES", "TEMP"), ("PRES_ADJUSTED", "TEMP_ADJUSTED"))
        )
        for i in np.flatnonzero(np.r_[True, np.diff(cycle) != 0]):
            if (
                way[i] != "A"
                or where[i] not in "12"
                or when[i] not in "12"
                or not (WEST < lon[i] < EAST and SOUTH < lat[i] < NORTH)
            ):
                continue
            p, t, qp, qt = (v[i] for v in (plain if mode[i] == "R" else best))
            good = (
                np.isin(qp, ["1", "2"]) & np.isin(qt, ["1", "2"]) & np.isfinite(p + t)
            )
            p, t = p[good], t[good]
            above, below = p[p <= DEEP], p[p > DEEP]
            if (
                not len(above)
                or not len(below)
                or DEEP - above.max() > NEAR
                or below.min() - DEEP > NEAR
            ):
                continue
            order = np.argsort(p)
            rows.append(
                (
                    int(number),
                    int(cycle[i]),
                    day[i],
                    lon[i],
                    lat[i],
                    np.interp(DEEP, p[order], t[order]),
                )
            )
    return rows


def profiles():
    index = pd.read_csv(
        io.BytesIO(gzip.decompress(get(f"{ARGO}/idx/ar_index_global_prof.txt.gz"))),
        comment="#",
        usecols=["file", "date", "latitude", "longitude"],
    ).dropna()
    when = pd.to_datetime(
        index["date"].astype("int64").astype(str),
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    inside = (
        (when >= START)
        & (when < END)
        & index["latitude"].between(SOUTH, NORTH)
        & index["longitude"].between(WEST, EAST)
    )
    folders = sorted({f.split("/profiles/")[0] for f in index["file"][inside]})
    numbers = [f.split("/")[1] for f in folders]
    assert len(set(numbers)) == len(numbers), "a float is with two data centres"
    print(
        len(folders), "floats,", int(inside.sum()), "profiles in the index", flush=True
    )
    with ProcessPoolExecutor(8) as pool:  # netCDF4 can't read in several threads
        rows = [row for part in pool.map(one_float, folders) for row in part]
    table = pd.DataFrame(
        rows, columns=["float", "cycle", "day", "lon", "lat", "celsius"]
    )
    return table[
        (table["day"] >= (START - EPOCH).astype(int))
        & (table["day"] < (END - EPOCH).astype(int))
    ]


class SeaLevel:
    """The daily maps in the box, in m, from 2010 on: (days, lat, lon)."""

    def __init__(self):
        about = json.loads(get(f"{LEVEL}/adt/.zarray"))
        size, codec = about["chunks"], numcodecs.get_codec(about["compressor"])
        self.lat, self.lon = (
            np.arange(n) / 8 - o + 1 / 16
            for n, o in ((about["shape"][1], 90), (about["shape"][2], 180))
        )
        days = [int((d - LEVEL_START).astype(int)) for d in (START, END)]
        spans = (
            (days[0], days[1]),
            *(
                tuple(int(np.searchsorted(axis, v)) for v in ends)
                for axis, ends in (
                    (self.lat, (SOUTH - 0.3, NORTH + 0.3)),
                    (self.lon, (WEST - 0.3, EAST + 0.3)),
                )
            ),
        )
        blocks = [
            range(a // s, (b - 1) // s + 1)
            for (a, b), s in zip(spans, size, strict=True)
        ]
        first = [b[0] * s for b, s in zip(blocks, size, strict=True)]
        out = np.full(
            [len(b) * s for b, s in zip(blocks, size, strict=True)], np.nan, np.float32
        )

        def one(key):
            try:
                raw = np.frombuffer(
                    codec.decode(get(f"{LEVEL}/adt/" + ".".join(map(str, key)))), "<i4"
                ).reshape(size)
            except urllib.error.HTTPError:
                return  # only land
            at = tuple(
                slice(k * s - f, k * s - f + s)
                for k, s, f in zip(key, size, first, strict=True)
            )
            out[at] = np.where(raw == about["fill_value"], np.nan, raw * 1e-4)

        with ThreadPoolExecutor(12) as pool:
            list(
                pool.map(
                    one,
                    [
                        (i, j, k)
                        for i in blocks[0]
                        for j in blocks[1]
                        for k in blocks[2]
                    ],
                )
            )
        cut = tuple(slice(a - f, b - f) for (a, b), f in zip(spans, first, strict=True))
        self.maps, self.lat, self.lon = (
            out[cut],
            self.lat[spans[1][0] : spans[1][1]],
            self.lon[spans[2][0] : spans[2][1]],
        )

    def at(self, day, lon, lat):
        """Between the four cells around a place, on the day itself."""
        t, x, y = (
            np.floor(day).astype(int) - int((START - EPOCH).astype(int)),
            (lon - self.lon[0]) * 8,
            (lat - self.lat[0]) * 8,
        )
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        u, v = x - i, y - j
        return (1 - v) * (
            (1 - u) * self.maps[t, j, i] + u * self.maps[t, j, i + 1]
        ) + v * ((1 - u) * self.maps[t, j + 1, i] + u * self.maps[t, j + 1, i + 1])


def sea_floor(lon, lat, zoom=6):
    """Depth of the sea floor in m, from the pixel (1.7 km) of the place."""
    size = 256 * 2**zoom
    column, row = (
        (lon + 180) / 360 * size,
        (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * size,
    )
    tiles = {
        k: np.round(
            imread(io.BytesIO(get(f"{FLOOR}/{zoom}/{k[0]}/{k[1]}.png")))[..., :3] * 255
        )
        @ [256, 1, 1 / 256]
        - 32768
        for k in set(
            zip(
                (column // 256).astype(int).ravel(),
                (row // 256).astype(int).ravel(),
                strict=True,
            )
        )
    }
    return -np.array(
        [
            tiles[int(c // 256), int(r // 256)][int(r % 256), int(c % 256)]
            for c, r in zip(column.ravel(), row.ravel(), strict=True)
        ]
    ).reshape(np.shape(lon))


def coast():
    """The outline of the land in and around the box, as a list of rings."""
    rings = []
    for shape in json.loads(get(LAND))["features"]:
        parts = shape["geometry"]["coordinates"]
        for polygon in (
            parts if shape["geometry"]["type"] == "MultiPolygon" else [parts]
        ):
            ring = np.array(polygon[0])
            inside = (
                (ring[:, 0] > WEST - 3)
                & (ring[:, 0] < EAST + 3)
                & (ring[:, 1] > SOUTH - 3)
                & (ring[:, 1] < NORTH + 3)
            )
            if inside.any():
                rings.append(
                    np.round(
                        np.clip(ring, [WEST - 4, SOUTH - 4], [EAST + 4, NORTH + 4]), 2
                    ).tolist()
                )
    return rings


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    table = profiles()
    print(len(table), "profiles with a good temperature")
    twice = table.assign(
        x=table["lon"].round(2), y=table["lat"].round(2), d=table["day"].round(1)
    ).duplicated(["x", "y", "d"], keep="first")
    same = table.duplicated(["float", "cycle"])
    print(
        int(twice.sum()),
        "at the same place and time,",
        int(same.sum()),
        "twice in one float",
    )
    table = table[~(twice | same)]
    level = SeaLevel()
    lon, lat = table["lon"].to_numpy(), table["lat"].to_numpy()
    table = table.assign(
        level=level.at(table["day"].to_numpy(), lon, lat), floor=sea_floor(lon, lat)
    )
    print(
        "no sea level at",
        int(table["level"].isna().sum()),
        "| no water below 400 m at",
        int((table["floor"] < 400).sum()),
    )
    table = table.dropna().sort_values(["float", "cycle"])
    table.to_csv(HERE / "data/profiles.csv", index=False, float_format="%.4f")
    keep = (
        (level.lon > WEST) & (level.lon < EAST),
        (level.lat > SOUTH) & (level.lat < NORTH),
    )
    x, y = np.meshgrid(level.lon[keep[0]], level.lat[keep[1]])
    maps = np.stack(
        [
            level.maps[int((d - START).astype(int))][np.ix_(keep[1], keep[0])]
            for d in MAPS
        ]
    )
    np.savez_compressed(
        HERE / "data/maps.npz",
        day=[int((d - EPOCH).astype(int)) for d in MAPS],
        lon=x[0],
        lat=y[:, 0],
        level=maps,
        floor=sea_floor(x, y).astype(np.float32),
    )
    (HERE / "data/coast.json").write_text(json.dumps(coast(), separators=(",", ":")))
    print(table.describe().round(2).to_string(), table["float"].nunique())
