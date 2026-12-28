"""What a microwave satellite saw over the Pacific, and the water vapour of a weather model, from the web into `data/track.npz`.

    PYTHONPATH=src uv run --no-project --with rasterio,h5py,pyyaml python reports/kern-edge-of-track/fetch_data.py

Half a minute. Run once; DVC keeps the result. The satellite is NOAA-20 with its sounder ATMS (22 channels, 96 looks from one
edge of the track to the other), from NOAA's public bucket. The water vapour is the analysis of the model GFS at the full hour
(midnight or noon UTC) next to the pass, at most `minutes` away.
"""

import io
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import rasterio

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SATELLITE = "https://noaa-nesdis-n20-pds.s3.amazonaws.com/"
MODEL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
WATER, LAND = "PWAT:entire", "LAND:surface"
(WEST, EAST), (SOUTH, NORTH) = CONFIG["longitudes"], CONFIG["latitudes"]
AROUND = 6  # files between two looks at where the satellite is
pool = ThreadPoolExecutor(32)


def get(url, span=None):
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={span}"} if span else {}
    )
    for wait in (1, 3, 9):
        try:
            return urllib.request.urlopen(request, timeout=60).read()
        except OSError:
            time.sleep(wait)
    return urllib.request.urlopen(request, timeout=60).read()


def names(kind, day):
    """The files of one day. The bucket lists 1,000 at a time."""
    out, more = [], True
    while more:
        start = f"&start-after={out[-1]}" if out else ""
        page = get(f"{SATELLITE}?list-type=2&prefix={kind}/{day:%Y/%m/%d}/{start}")
        found = re.findall(r"<Key>([^<]*)", page.decode())
        out, more = out + found, len(found) == 1000
    return out


def stamp(name):
    return re.search(r"_d(\d{8}_t\d{7})", name)[1]


def places(name):
    """Latitude and longitude of each look, a row for each scan."""
    with h5py.File(io.BytesIO(get(SATELLITE + name))) as f:
        g = f["All_Data/ATMS-SDR-GEO_All"]
        return g["BeamLatitude"][:, :, 0], g["BeamLongitude"][:, :, 0] % 360


def temperatures(name):
    """Brightness temperature of each look in the 22 channels   [K]."""
    with h5py.File(io.BytesIO(get(SATELLITE + name))) as f:
        g = f["All_Data/ATMS-SDR_All"]
        slope, shift = g["BrightnessTemperatureFactors"][:2]
        raw = g["BrightnessTemperature"][:].astype(float)
    return np.where(raw < 65528, raw * slope + shift, np.nan)


def model(hour, what, lat, lon):
    """A field of the weather model at the nearest cell of 0.25 degrees."""
    base = f"{MODEL}gfs.{hour:%Y%m%d}/{hour:%H}/atmos/gfs.t{hour:%H}z.pgrb2.0p25.f000"
    rows = get(base + ".idx").decode().splitlines()
    i = next(i for i, row in enumerate(rows) if what in row)
    first, last = (int(row.split(":")[1]) for row in rows[i : i + 2])
    with (
        rasterio.MemoryFile(get(base, f"{first}-{last - 1}")) as file,
        file.open() as f,
    ):
        field, west = f.read(1), f.transform.c + 0.125
    # looks without a place have a latitude of -999; the box leaves them out later
    row = ((90 - np.clip(lat, -90, 90)) / 0.25).round().astype(int)
    return field[row, (((lon - west) % 360) / 0.25).round().astype(int) % 1440]


def seen(hour):
    """All looks of the satellite in the box, close to one hour."""
    span = timedelta(minutes=CONFIG["minutes"])
    days = sorted({(hour - span).date(), (hour + span).date()})
    when = lambda k: datetime.strptime(stamp(k)[:15], "%Y%m%d_t%H%M%S")
    pick = lambda kind: {
        stamp(k): k for d in days for k in names(kind, d) if abs(when(k) - hour) < span
    }
    where, what = pick("ATMS-SDR-GEO"), pick("ATMS-SDR")
    order = sorted(where.keys() & what.keys())
    box = lambda lat, lon, m=0: (
        (lat > SOUTH - m)
        & (lat < NORTH + m)
        & (lon > WEST - m / 2)
        & (lon < EAST + m / 2)
    )
    near = [
        i
        for i, p in zip(
            range(0, len(order), AROUND),
            pool.map(lambda k: places(where[k]), order[::AROUND]),
            strict=True,
        )
        if box(*p, 14).any()
    ]
    order = [
        k
        for j, k in enumerate(order)
        if any(abs(i - j) <= AROUND // 2 + 1 for i in near)
    ]
    spots = list(pool.map(lambda k: places(where[k]), order))
    kept = [(k, p) for k, p in zip(order, spots, strict=True) if box(*p).any()]
    lat, lon = (np.concatenate([p[j] for _, p in kept]) for j in range(2))
    heat = np.concatenate(list(pool.map(lambda kp: temperatures(what[kp[0]]), kept)))
    water, land = (model(hour, f, lat, lon) for f in (WATER, LAND))
    good = box(lat, lon) & (land < 0.5) & np.isfinite(heat).all(-1)
    return dict(lat=lat, lon=lon, heat=heat, water=water, good=good)


if __name__ == "__main__":
    first = datetime.fromisoformat(CONFIG["first"])
    hours = [
        first + timedelta(days=d, hours=h) for d in CONFIG["days"] for h in (0, 12)
    ]
    with ThreadPoolExecutor(4) as few:
        passes = list(few.map(seen, hours))
    thin = CONFIG["every"]
    out = {k: [] for k in ("heat", "water", "beam", "passage", "lat", "lon")}
    for number, p in enumerate(passes):
        rows, beams = np.nonzero(p["good"])
        keep = (rows % thin == 0) & (beams % thin == 0)
        at = rows[keep], beams[keep]
        for k in ("heat", "water", "lat", "lon"):
            out[k].append(p[k][at])
        out["beam"].append(at[1])
        out["passage"].append(np.full(keep.sum(), number))
        print(hours[number], keep.sum(), round(float(p["water"][at].mean()), 1), "mm")
    out = {k: np.concatenate(v) for k, v in out.items()}
    # one pass with every look, for the maps
    shown = passes[CONFIG["shown"]]
    shown["heat"] = np.nan_to_num(shown["heat"])
    centi = lambda a: (100 * a).round().astype(np.uint16)
    np.savez_compressed(
        HERE / "data/track.npz",
        heat=centi(out["heat"]),
        water=out["water"].astype(np.float32),
        beam=out["beam"].astype(np.uint8),
        passage=out["passage"].astype(np.uint8),
        lat=out["lat"].astype(np.float32),
        lon=out["lon"].astype(np.float32),
        **{
            f"shown_{k}": centi(v) if k == "heat" else v.astype(np.float32)
            for k, v in shown.items()
            if k != "good"
        },
        shown_good=shown["good"],
    )
    pool.shutdown()
