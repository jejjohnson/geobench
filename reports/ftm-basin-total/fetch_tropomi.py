"""Writes `data/tropomi.npz`: each look of TROPOMI at the basin in 2024, cut out of the
orbits on AWS. Not a stage: it reads 30 GB in a few minutes."""

import concurrent.futures as futures
import datetime as dt
import io
import re
import urllib.parse
from pathlib import Path

import h5py
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
NAME = re.compile(r"CH4____(\d{8})T(\d\d)(\d\d)\d\d_\w+?_(\d{5})_")
RESULTS, INPUT, SIGHT = (
    f"PRODUCT/SUPPORT_DATA/{k}/"
    for k in ("DETAILED_RESULTS", "INPUT_DATA", "GEOLOCATIONS")
)
FIELDS = dict(
    x="PRODUCT/methane_mixing_ratio_bias_corrected",
    sigma="PRODUCT/methane_mixing_ratio_precision",
    lat="PRODUCT/latitude",
    lon="PRODUCT/longitude",
    albedo=RESULTS + "surface_albedo_SWIR",
    nir=RESULTS + "surface_albedo_NIR",
    aerosol=RESULTS + "aerosol_optical_thickness_SWIR",
    chi2=RESULTS + "chi_square_SWIR",
    pressure=INPUT + "surface_pressure",
    height=INPUT + "surface_altitude",
    vza=SIGHT + "viewing_zenith_angle",
)


def files(day):
    """The newest file of each orbit that comes over the basin on a day."""
    ask = {"list-type": 2, "prefix": CONFIG["folder"].format(day=day)}
    page = download(CONFIG["bucket"] + "?" + urllib.parse.urlencode(ask)).decode()
    out = {}
    for key in sorted(re.findall(r"<Key>([^<]+\.nc)</Key>", page)):
        _, hour, minute, orbit = NAME.search(key).groups()
        if (
            CONFIG["starts"][0]
            <= int(hour) + int(minute) / 60
            <= CONFIG["starts"][1]
        ):
            out[orbit] = key
    return list(out.items())


def cut(job):
    """The readings of one orbit in the box, a row each."""
    orbit, key = job
    raw = download(CONFIG["bucket"] + key)
    south, north, west, east = CONFIG["box"]
    try:
        with h5py.File(io.BytesIO(raw)) as f:
            lat, lon = (f[FIELDS[k]][0] for k in ("lat", "lon"))
            inside = (lat > south) & (lat < north) & (lon > west) & (lon < east)
            rows = np.flatnonzero(inside.any(1))
            if not len(rows):
                return None
            part = slice(rows[0], rows[-1] + 1)
            there = f[FIELDS["x"]][0, part] < 1e5  # a hole is 9.97e36
            good = f["PRODUCT/qa_value"][0, part] >= CONFIG["least"]
            at = np.nonzero(inside[part] & there & good)
            if not len(at[0]):
                return None
            out = {k: f[v][0, part][at].astype("f4") for k, v in FIELDS.items()}
            out["quality"] = f["PRODUCT/qa_value"][0, part][at].astype("u1")
            # how much of a change near the ground the reading feels, lowest layer first
            kernel = f[RESULTS + "column_averaging_kernel"][0, part][at]
            out["kernel"] = kernel[:, ::-1][:, :4].astype("f4")
            out["row"], out["column"] = at[0] + rows[0], at[1]
            ref = np.datetime64(str(f.attrs["time_reference"])[2:21].rstrip("Z'"))
            late = f["PRODUCT/delta_time"][0, part]
            late = late if late.ndim == 1 else late[:, 0]
            out["time"] = ref + late[at[0]].astype("timedelta64[ms]")
            out["orbit"] = np.full(len(at[0]), int(orbit))
    except OSError as error:
        print("broken", orbit, error)
        return None
    return out


if __name__ == "__main__":
    first, last = (dt.date.fromisoformat(d) for d in CONFIG["days"])
    days = [first + dt.timedelta(k) for k in range((last - first).days + 1)]
    with futures.ThreadPoolExecutor(CONFIG["workers"]) as pool:
        jobs = [j for found in pool.map(files, days) for j in found]
    print(len(jobs), "orbits", flush=True)
    with futures.ProcessPoolExecutor(CONFIG["workers"]) as pool:
        got = [g for g in pool.map(cut, jobs) if g]
    np.savez_compressed(
        HERE / "data/tropomi.npz", **{k: np.concatenate([g[k] for g in got]) for k in got[0]}
    )
    print(len(got), "looks with readings,", sum(len(g["x"]) for g in got), "readings")
