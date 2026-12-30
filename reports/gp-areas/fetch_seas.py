"""The hot days of 98 named seas in 2016, from the web into `data/`. Run once; DVC keeps the result.

    PYTHONPATH=src uv run --with h5py,numcodecs,numpy,pandas,pyshp,scipy,shapely,pyyaml python reports/gp-areas/fetch_seas.py

It takes a few minutes, and reads the daily maps without keeping them.

Three public archives, none of which needs an account:

- `seas.json`: the named seas of Natural Earth that touch at least one other, and which ones touch.
- `buoys.csv.gz`: the noon readings (UTC) of NOAA's drifting buoys in these seas, without the daily warming
  of the surface, and the temperature that only 10 % of the days of 1991 to 2020 exceed there and then.
- `satellite.csv.gz`: the share of each sea that was above that threshold on each day, in NOAA's daily
  map (OISST v2.1). This is the answer that the models don't see.
"""

import http.client
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import h5py
import numcodecs
import numpy as np
import pandas as pd
import shapefile
from shapely import points
from shapely.affinity import translate
from shapely.geometry import box, shape
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
EARTH = "https://naturalearth.s3.amazonaws.com/{scale}_physical/ne_{scale}_{name}.zip"
MAPS = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr/{day:%Y%m}/oisst-avhrr-v02r01.{day:%Y%m%d}.nc"
BUOYS = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr/"
YEAR, FIRST, LAST = CONFIG["year"], CONFIG["first"], CONFIG["last"]
HOT, WINDOW = (
    CONFIG["hot"],
    CONFIG["window"],
)  # above 90 % of the days within 5 days of the date, as in Hobday et al. (2016)
TOUCH_KM, SMALLEST = (
    CONFIG["touch_km"],
    CONFIG["smallest"],
)  # a gap that still counts as touching; square degrees
MANY = CONFIG[
    "many"
]  # a sea with more cells than this gives every second one, east and north
LEFT_OUT = """Hudson Bay|James Bay|Foxe Basin|Ungava Bay|Hudson Strait|Frobisher Bay|Cumberland Sound|Hamilton Inlet|
Amazon River|Saint Lawrence River|Lago de Maracaibo|Lagoa dos Patos|Yangtze River|Caspian Sea|Garabogaz Bay|Pamlico Sound|
Trondheimsfjorden|Estrecho de Magellanes|Bay Inútil|Vestfjorden|Norton Sound|Gulf of Anadyr'|Shelikhova Gulf|
Kotzebue Sound|Karaginskiy Gulf|Canal Perigoso|Uda Bay|Gulf of Sakhalin|Weddell Sea""".replace(
    "\n", ""
).split("|")
NORTHERN = CONFIG["northern"]  # the only ones kept beyond 60.5 degrees


def read(address):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer:
                return answer.read()
        except (OSError, http.client.HTTPException):
            if attempt == 5:
                raise
            time.sleep(1 + attempt)
    return None


# ---- the seas
def outlines(scale, name):
    folder = zipfile.ZipFile(io.BytesIO(read(EARTH.format(scale=scale, name=name))))
    parts = {
        end: io.BytesIO(folder.read(f"ne_{scale}_{name}.{end}"))
        for end in ("shp", "dbf", "shx")
    }
    return [
        (r.record.as_dict(), make_valid(shape(r.shape.__geo_interface__)))
        for r in shapefile.Reader(**parts).iterShapeRecords()
    ]


def gap_km(a, b):
    """The shortest way between two outlines, also across 180 degrees."""
    ways = []
    for shift in (0, 360, -360):
        from_, to = (p.coords[0] for p in nearest_points(a, translate(b, xoff=shift)))
        ways.append(
            111.2
            * np.hypot(
                (from_[0] - to[0]) * np.cos(np.radians((from_[1] + to[1]) / 2)),
                from_[1] - to[1],
            )
        )
    return min(ways)


def seas():
    """Names, outlines, links and parts, sorted by the size of the part and then from west to east."""
    kept = [
        (r["name"], area)
        for r, area in outlines("10m", "geography_marine_polys")
        if r["featurecla"] != "ocean"
        and r["name"]
        and r["name"] not in LEFT_OUT
        and area.area >= SMALLEST
        and (abs(area.centroid.y) < 60.5 or r["name"] in NORTHERN)
    ]
    touch = [
        (i, j)
        for i in range(len(kept))
        for j in range(i)
        if gap_km(kept[i][1], kept[j][1]) <= TOUCH_KM
    ]
    part = list(range(len(kept)))
    for _ in kept:  # the smallest number spreads through each part
        for i, j in touch:
            part[i] = part[j] = min(part[i], part[j])
    groups = sorted(
        (np.flatnonzero(np.array(part) == p) for p in sorted(set(part))),
        key=lambda g: -len(g),
    )
    order = [
        int(i)
        for g in groups
        if len(g) > 1
        for i in sorted(g, key=lambda i: kept[i][1].centroid.x)
    ]
    alone = [int(g[0]) for g in groups if len(g) == 1]
    place = {i: k for k, i in enumerate(order)}
    number = {p: k for k, p in enumerate(dict.fromkeys(part[i] for i in order))}
    links = [(place[i], place[j]) for i, j in touch]
    return (
        [kept[i] for i in order],
        [kept[i] for i in alone],
        links,
        [number[part[i]] for i in order],
    )


def drawing(area, coarse, smallest):
    """Rings of whole tenths of a degree on a map that starts at 30 W and goes east."""
    turned = unary_union(
        [
            area.intersection(box(-30, -90, 180, 90)),
            translate(area.intersection(box(-180, -90, -30, 90)), xoff=360),
        ]
    ).buffer(0)
    turned = turned.intersection(box(-30, -58, 330, 74))
    simple = turned.simplify(coarse).buffer(0)
    rings = [
        (np.array(p.exterior.coords[:-1]) * 10).round().astype(int).ravel().tolist()
        for p in getattr(simple, "geoms", [simple])
        if p.area >= smallest
    ]
    middle = max(
        getattr(turned, "geoms", [turned]), key=lambda p: p.area
    ).representative_point()
    return dict(at=[round(middle.x, 1), round(middle.y, 1)], r=rings)


def sea_of(areas, lon, lat):
    """The number of the sea around each place, the smallest if there are several, or -1."""
    where, sea = STRtree(areas).query(
        points((lon + 180) % 360 - 180, lat), predicate="intersects"
    )
    out = np.full(len(lon), -1)
    for k in np.argsort(
        [-areas[s].area for s in sea], kind="stable"
    ):  # the smallest is written last
        out[where[k]] = sea[k]
    return out


# ---- the satellite's daily map, at the cells inside the seas
def cut(day, rows, columns):
    with h5py.File(io.BytesIO(read(MAPS.format(day=day)))) as f:
        return f["sst"][0, 0][rows, columns]  # int16, 0.01 degrees


def block(days, rows, columns):
    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(lambda d: cut(d, rows, columns), days)))


def temperatures(days, rows, columns):
    parts = [days[i : i + 64] for i in range(0, len(days), 64)]
    with ProcessPoolExecutor(5) as pool:
        return np.concatenate(
            list(pool.map(block, parts, [rows] * len(parts), [columns] * len(parts)))
        )


def thresholds(sst, days, dates):
    """The 90 % quantile of the days around each date, over all years: (dates, cells)."""

    def one(date):
        near = np.zeros(len(days), bool)
        for year in range(FIRST, LAST + 1):
            middle = pd.Timestamp(
                year=year,
                month=date.month,
                day=min(date.day, 28) if date.month == 2 else date.day,
            )
            near |= np.abs((days - middle).days) <= WINDOW
        chosen = sst[near]
        k = int(np.ceil(HOT * len(chosen))) - 1
        return np.partition(chosen, k, axis=0)[k]

    with ThreadPoolExecutor(4) as pool:
        return np.stack(list(pool.map(one, dates)))


# ---- the buoys
def buoys(dates):
    """Noon readings of the year: day, buoy, place and temperature without the daily warming."""
    about = json.loads(read(BUOYS + ".zmetadata"))["metadata"]

    def chunk(name, i):
        a = about[f"{name}/.zarray"]
        return np.frombuffer(
            numcodecs.get_codec(a["compressor"]).decode(read(f"{BUOYS}{name}/{i}")),
            a["dtype"],
        )

    rows, first, last = (
        chunk(name, 0) for name in ("rowsize", "start_date", "end_date")
    )
    start, end = (t.timestamp() for t in (dates[0], dates[-1] + pd.Timedelta(days=1)))
    edge, size, flags = (
        np.r_[0, np.cumsum(rows)],
        about["time/.zarray"]["chunks"][0],
        about["flg_sst1/.zarray"]["chunks"][0],
    )
    active = np.flatnonzero((first < end) & (last >= start))
    needed = sorted(
        {
            c
            for i in active
            for c in range(edge[i] // size, (edge[i + 1] - 1) // size + 1)
        }
    )
    flag_of = {
        c: None
        for c in sorted(
            {c * size // flags for c in needed}
            | {((c + 1) * size - 1) // flags for c in needed}
        )
        if c * flags < edge[-1]
    }
    with ThreadPoolExecutor(8) as pool:
        flag_of = dict(
            zip(flag_of, pool.map(lambda c: chunk("flg_sst1", c), flag_of), strict=True)
        )

    def one(c):
        when, lat, lon, warm = (
            chunk(name, c) for name in ("time", "lat", "lon", "sst1")
        )
        row = np.arange(len(when)) + c * size
        k = np.flatnonzero(
            (when >= start) & (when < end) & (when % 86400 == 43200) & (row < edge[-1])
        )
        good = np.array([flag_of[r // flags][r % flags] for r in row[k]], int) == 5
        k = k[good]
        return pd.DataFrame(
            dict(
                day=((when[k] - start) // 86400).astype(int),
                buoy=np.searchsorted(edge, row[k], "right") - 1,
                lon=lon[k],
                lat=lat[k],
                temp_c=warm[k] - 273.15,
            )
        )

    with ThreadPoolExecutor(8) as pool:
        return pd.concat(pool.map(one, needed), ignore_index=True)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    kept, alone, links, part = seas()
    areas = [a for _, a in kept]
    drawn = [
        dict(name=n, **drawing(a, 0.25 if a.area > 30 else 0.12, 0.05))
        for n, a in kept + alone
    ]
    land = drawing(unary_union([a for _, a in outlines("110m", "land")]), 0.3, 1.0)["r"]
    (HERE / "data/seas.json").write_text(
        json.dumps(
            dict(seas=drawn, links=links, part=part, land=land), ensure_ascii=False
        ),
        encoding="utf-8",
    )

    dates = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31")
    table = buoys(dates)
    table["sea"] = sea_of(areas, table.lon.to_numpy(), table.lat.to_numpy())
    table = table[table.sea >= 0].sort_values(["day", "sea", "buoy"])

    with h5py.File(io.BytesIO(read(MAPS.format(day=dates[0])))) as f:
        lat, lon, wet = f["lat"][:], f["lon"][:], f["sst"][0, 0] > -999
    rows, columns = np.nonzero(wet)
    sea = sea_of(areas, lon[columns].astype(float), lat[rows].astype(float))
    use = (sea >= 0) & (
        (np.bincount(sea[sea >= 0], minlength=len(areas))[sea] <= MANY)
        | ((rows % 2 == 0) & (columns % 2 == 0))
    )
    rows, columns, sea = rows[use], columns[use], sea[use]
    print(
        len(kept),
        "seas,",
        len(links),
        "links,",
        len(rows),
        "cells, fewest",
        np.bincount(sea, minlength=len(areas)).min(),
        flush=True,
    )

    days = pd.date_range(f"{FIRST - 1}-12-25", f"{LAST + 1}-01-06")
    sst = temperatures(days, rows, columns)
    limit = thresholds(sst, days, dates)
    now = sst[days.get_indexer(dates)]

    weight = np.cos(np.radians(lat[rows]))
    whole = np.bincount(sea, weight)
    share = np.stack([np.bincount(sea, weight * hot) / whole for hot in now > limit])
    pd.DataFrame(
        dict(
            day=np.repeat(np.arange(len(dates)), len(kept)),
            sea=np.tile(np.arange(len(kept)), len(dates)),
            hot=share.ravel().round(4),
        )
    ).to_csv(
        HERE / "data/satellite.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )

    cell = np.zeros(len(table), int)
    for s, group in table.groupby("sea"):
        mine = np.flatnonzero(sea == s)
        at = table.index.get_indexer(group.index)
        east = (group.lon.to_numpy()[:, None] - lon[columns[mine]] + 180) % 360 - 180
        cell[at] = mine[
            np.argmin(
                (east * weight[mine]) ** 2
                + (group.lat.to_numpy()[:, None] - lat[rows[mine]]) ** 2,
                axis=1,
            )
        ]
    table["limit_c"], table["satellite_c"] = (
        limit[table.day, cell] / 100,
        now[table.day, cell] / 100,
    )
    table.round(dict(lon=3, lat=3, temp_c=3)).to_csv(
        HERE / "data/buoys.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
    print(len(table), "readings")
