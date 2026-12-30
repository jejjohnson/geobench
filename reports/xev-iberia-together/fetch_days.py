"""The highest temperature and the rain of each day at the long stations of mainland Spain and the Balearic Islands, from GHCN-Daily. Run by hand: the result is `data/`, kept by DVC.

cd reports/xev-iberia-together && env PYTHONPATH=../../src uv run python fetch_days.py
"""

import gzip
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
KINDS = {"heat": "TMAX", "rain": "PRCP"}


def places():
    """The Spanish stations of the archive that lie in the box and may be long enough."""
    text = download(f"{CONFIG['archive']}/ghcnd-stations.txt").decode()
    spans = [(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)]
    names = ["id", "lat", "lon", "altitude", "name"]
    where = pd.read_fwf(io.StringIO(text), colspecs=spans, names=names).set_index("id")
    where = where[where.index.str.startswith("SP") & (where.lat > CONFIG["south"])]
    text = download(f"{CONFIG['archive']}/ghcnd-inventory.txt").decode()
    held = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None)
    held = held[held[3].isin(KINDS.values())]
    long = held[held[5] - held[4] + 1 >= CONFIG["whole"]].groupby(0).size()
    where = where[where.index.isin(long[long == len(KINDS)].index)].copy()
    # The archive has lost the minus of longitudes between -1 and 0 degrees.
    lost = where.lon.between(0, 1) & ~where.index.isin(CONFIG["positive"])
    where.loc[lost, "lon"] *= -1
    return where.sort_index()


def record(station, days):
    """Both records of a station in tenths, without the values that failed a check."""
    raw = download(f"{CONFIG['archive']}/csv.gz/by_station/{station}.csv.gz")
    table = pd.read_csv(
        io.BytesIO(gzip.decompress(raw)),
        header=None,
        usecols=[1, 2, 3, 5],
        names=["id", "day", "kind", "value", "note", "failed", "source", "hour"],
        dtype={"failed": str, "day": str},
    )
    table = table[table.failed.isna()]
    out = {}
    for kind, code in KINDS.items():
        one = table[table.kind == code]
        one = pd.Series(one.value.to_numpy(float), pd.to_datetime(one.day))
        out[kind] = one.reindex(days).to_numpy()
    return out


if __name__ == "__main__":
    first, last = CONFIG["years"]
    days = pd.date_range(f"{first}-01-01", f"{last}-12-31")
    where = places()
    with ThreadPoolExecutor(8) as pool:
        records = list(pool.map(lambda s: record(s, days), where.index))
    enough = np.array(
        [
            all(np.isfinite(r[k]).sum() > 365 * CONFIG["whole"] for k in KINDS)
            for r in records
        ]
    )
    records = [r for r, e in zip(records, enough, strict=True) if e]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/days.npz",
        **{
            k: np.nan_to_num(np.stack([r[k] for r in records], 1), nan=-999).astype(
                "i2"
            )
            for k in KINDS
        },
    )
    where[enough].to_csv(HERE / "data/stations.csv")
    print(f"{enough.sum()} of {len(where)} stations, {len(days)} days")
