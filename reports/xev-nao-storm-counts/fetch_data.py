"""The lows of the North Atlantic from 1950 on, and two indices of its winters. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-nao-storm-counts && env PYTHONPATH=../../src uv run python fetch_data.py

The tracks are those of Li (2026), found in ERA5 (CC BY 4.0, 195 MB for the hemisphere). `lows.csv` has the fixes of
December to March in a box round the ocean, and `indices.csv` the monthly NAO and East Atlantic pattern of NOAA's CPC.
"""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.indices import kept_years, read_index


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
MONTHS = read_settings(HERE / "lows.py")["months"]
TRACKS = "https://zenodo.org/api/records/24207510/files/ERA5_NH_Cyclone_System_Tracks_1940-2024.zip/content"
INDEX = "https://psl.noaa.gov/data/correlation/{}.data"
MISSING = -99.0  # and below, in the files of the indices


def fixes(archive):
    """Every fix of a low in the box, with its time, its place, its pressure in hPa and the number of its track."""
    box, out = CONFIG["box"], []
    for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
        year = int(name[-10:-6])
        if not CONFIG["years"][0] <= year <= CONFIG["years"][1]:
            continue
        columns = ["dtime", "lat", "lon", "sid", "p_cent", "type"]
        rows = pd.read_csv(archive.open(name), usecols=columns)
        # type 0 is a placeholder of the tracker, not a centre
        rows = rows[rows.type.ne(0) & rows.lat.between(box["south"], box["north"])]
        rows = rows[rows.lon.between(box["west"], box["east"])]
        out.append(rows.assign(file=int(name[-10:-4])))
    rows = pd.concat(out, ignore_index=True)
    time = pd.to_datetime(rows.dtime.astype(str), format="%Y%m%d%H")
    rows = rows.assign(
        time=time,
        hPa=(rows.p_cent / 100).round(1),
        track=rows.groupby(["file", "sid"]).ngroup(),
    )
    rows = rows[time.dt.month.isin(MONTHS)].round({"lat": 2, "lon": 2})
    # a track that goes on in the next month is in both files: its fixes count once
    rows = rows.drop_duplicates(["time", "lat", "lon"], keep="last")
    return rows[["track", "time", "lat", "lon", "hPa"]].sort_values(["track", "time"])


def index(name):
    """One value a month, from NOAA's table with a row a year. Only the years of the tracks."""
    path = HERE / f"data/{name}.data"
    path.write_bytes(kept_years(download(INDEX.format(name)), *CONFIG["years"]))
    months = {
        pd.Period(year=y, month=m, freq="M"): v
        for (y, m), v in read_index(path).items()
    }
    if min(months.values()) < MISSING:
        raise ValueError(f"a month of {name} is missing")
    return pd.Series(months, name=name)


if __name__ == "__main__":
    # a copy that is already here can be given by its path
    raw = Path(sys.argv[1]).read_bytes() if sys.argv[1:] else download(TRACKS)
    if hashlib.sha256(raw).hexdigest() != CONFIG["sha256"]:
        raise ValueError("this is not the archive that the page is written for")
    (HERE / "data").mkdir(exist_ok=True)
    lows = fixes(zipfile.ZipFile(io.BytesIO(raw)))
    lows.to_csv(HERE / "data/lows.csv", index=False)
    indices = pd.concat([index("nao"), index("ea")], axis=1).rename_axis("month")
    indices.to_csv(HERE / "data/indices.csv")
    print(len(lows), "fixes of", lows.track.nunique(), "lows;", len(indices), "months")
