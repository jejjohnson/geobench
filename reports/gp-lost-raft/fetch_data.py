"""Drifting buoys, currents and sea temperature off Newfoundland, spring 2012. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=src uv run --no-project --with netCDF4,numpy,numcodecs,shapely,pyyaml,scipy python reports/gp-lost-raft/fetch_data.py

Four public sources, no login:

- the buoys: place and water temperature of drifting buoys, ICOADS release 3.0 at NCEI (three files of about 75 MB);
- the currents: daily maps of the geostrophic current from all altimeters, every 0.125° (Copernicus Marine,
  SEALEVEL_GLO_PHY_L4_MY_008_047);
- the sea temperature: daily maps from infrared and microwave satellites alone, every 0.05° (ESA SST CCI version 3,
  Copernicus Marine SST_GLO_SST_L4_REP_OBSERVATIONS_010_024). No buoy went into them, so the buoys can judge them;
- the coast (Natural Earth, 1:50 million).

`buoys.npz` has one row a buoy and day: the mean place and temperature of the day. `maps.npz` has the maps of every day.
"""

import json
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
from shapely.geometry import box, shape

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ICOADS = "https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/2010/ICOADS_R3.0.0_{}.nc"
STORE = "https://s3.waw3-1.cloudferro.com/mdl-arco-{}/arco/"
CURRENT = (
    STORE.format("geo-045")
    + "SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/geoChunked.zarr"
)
WATER = (
    STORE.format("time-046")
    + "SST_GLO_SST_L4_REP_OBSERVATIONS_010_024/ESACCI-GLO-SST-L4-REP-OBS-SST_202603/timeChunked.zarr"
)
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"
WEST, SOUTH, EAST, NORTH = CONFIG["frame"]
FIRST, DAYS = np.datetime64(CONFIG["first"]), CONFIG["days"]


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=600).read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            continue
    raise OSError(url)


def month(name):
    """Day since `first`, buoy, lat, lon, °C of every report of a drifting buoy in the frame."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(get(ICOADS.format(name)))
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            nc.set_auto_maskandscale(True)
            number = lambda n: np.ma.filled(nc[n][:].astype(float), np.nan)
            lat, lon, hour, water, kind = (
                number(n) for n in ("lat", "lon", "HR", "SST", "PT")
            )
            lon = np.where(lon > 180, lon - 360, lon)
            keep = (
                (kind == CONFIG["drifter"])
                & (lat > SOUTH)
                & (lat < NORTH)
                & (lon > WEST)
                & (lon < EAST)
                & np.isfinite(hour)
            )
            words = lambda n: [
                b"".join(w).decode().strip() for w in np.ma.filled(nc[n][keep], b" ")
            ]
            date = np.array(
                [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in words("date")], "datetime64[D]"
            )
            return (
                (date - FIRST).astype(int) + hour[keep] / 24,
                np.array(words("ID")),
                lat[keep],
                lon[keep],
                water[keep],
            )


def by_day(day, name, lat, lon, water):
    """The mean of each buoy and day that has enough reports, without buoys that jump."""
    rows = []
    for who in np.unique(name):
        for d in range(DAYS):
            k = (name == who) & (np.floor(day) == d)
            if (
                k.sum() < CONFIG["reports"]
                or not np.isfinite(water[k]).any()
                or np.ptp(lat[k]) > CONFIG["jump"]
                or np.ptp(lon[k]) > CONFIG["jump"]
            ):
                continue
            rows.append((who, d, lat[k].mean(), lon[k].mean(), np.nanmedian(water[k])))
    return rows


def cube(store, name, cells, origin, day0, average):
    """Daily maps in the frame, NaN on land, from the chunks of a zarr store: (day, lat, lon) and the two axes."""
    about, more = (
        json.loads(get(f"{store}/{name}/{f}")) for f in (".zarray", ".zattrs")
    )
    size, codec = about["chunks"], numcodecs.get_codec(about["compressor"])
    t0 = int((FIRST - np.datetime64(day0)).astype(int))
    spans = (
        (t0, t0 + DAYS),
        *(
            (round((a - o) * cells), round((b - o) * cells))
            for a, b, o in ((SOUTH, NORTH, origin[0]), (WEST, EAST, origin[1]))
        ),
    )
    blocks = [
        range(a // s, (b - 1) // s + 1) for (a, b), s in zip(spans, size, strict=True)
    ]
    out = np.full([b - a for a, b in spans], np.nan, np.float32)

    def one(key):
        try:
            raw = np.frombuffer(
                codec.decode(get(f"{store}/{name}/" + ".".join(map(str, key)))),
                about["dtype"],
            ).reshape(size)
        except urllib.error.HTTPError as error:
            if error.code not in (
                403,
                404,
            ):  # the store says 403 for a chunk that it does not have
                raise
            return  # only land
        low = [k * s for k, s in zip(key, size, strict=True)]
        cut = [
            (max(a, k), min(b, k + s))
            for (a, b), k, s in zip(spans, low, size, strict=True)
        ]
        part = raw[
            tuple(slice(a - k, b - k) for (a, b), k in zip(cut, low, strict=True))
        ]
        out[
            tuple(
                slice(a - s[0], b - s[0]) for (a, b), s in zip(cut, spans, strict=True)
            )
        ] = np.where(part == about["fill_value"], np.nan, part * more["scale_factor"])

    with ThreadPoolExecutor(12) as pool:
        list(
            pool.map(
                one,
                [(i, j, k) for i in blocks[0] for j in blocks[1] for k in blocks[2]],
            )
        )
    axes = [
        o + (np.arange(a, b) + 0.5) / cells
        for (a, b), o in zip(spans[1:], origin, strict=True)
    ]
    n = average
    if n > 1:
        out = out.reshape(DAYS, out.shape[1] // n, n, out.shape[2] // n, n).mean((2, 4))
        axes = [a.reshape(-1, n).mean(1) for a in axes]
    return out, *axes


def coast():
    window, rings = box(WEST, SOUTH, EAST, NORTH), []
    for feature in json.loads(get(LAND))["features"]:
        part = shape(feature["geometry"]).buffer(0).intersection(window)
        rings += [
            np.array(p.simplify(0.02).exterior.coords).round(2).ravel().tolist()
            for p in getattr(part, "geoms", [part])
            if p.area > 0.01
        ]
    return rings


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(month, CONFIG["months"]))
    rows = by_day(*(np.concatenate(p) for p in zip(*parts, strict=True)))
    name, day, lat, lon, water = (np.array(c) for c in zip(*rows, strict=True))
    print(len(rows), "days of", len(np.unique(name)), "buoys")
    np.savez_compressed(
        HERE / "data/buoys.npz",
        name=name,
        day=day,
        lat=lat.round(4),
        lon=lon.round(4),
        water=water.round(2),
    )
    u, lat, lon = cube(CURRENT, "ugos", 8, (-90, -180), "1993-01-01", 1)
    v, *_ = cube(CURRENT, "vgos", 8, (-90, -180), "1993-01-01", 1)
    celsius, slat, slon = cube(
        WATER, "analysed_sst", 20, (-90, -180), "1980-01-01", CONFIG["average"]
    )
    print(
        "current",
        u.shape,
        np.nanmax(abs(u)),
        "water",
        celsius.shape,
        np.nanmin(celsius),
        np.nanmax(celsius),
    )
    small = lambda x, scale: np.where(
        np.isfinite(x), np.round(x * scale), -32768
    ).astype(np.int16)
    np.savez_compressed(
        HERE / "data/maps.npz",
        u=small(u, 1e4),
        v=small(v, 1e4),
        lat=lat,
        lon=lon,
        water=small(celsius, 100),
        water_lat=slat,
        water_lon=slon,
    )
    (HERE / "data/land.json").write_text(json.dumps(coast(), separators=(",", ":")))
