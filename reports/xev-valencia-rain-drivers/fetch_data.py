"""Every low round the western Mediterranean from 1950 to 2024. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-valencia-rain-drivers && env PYTHONPATH=../../src uv run python fetch_data.py [archive.zip]

The tracks are those of Li (2026), found in ERA5 (CC BY 4.0, 195 MB for the hemisphere). `lows.csv` has the centres in a box, every six hours in all months.
"""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
TRACKS = "https://zenodo.org/api/records/24207510/files/ERA5_NH_Cyclone_System_Tracks_1940-2024.zip/content"


if __name__ == "__main__":
    # a copy that is already here can be given by its path
    raw = Path(sys.argv[1]).read_bytes() if sys.argv[1:] else download(TRACKS)
    if hashlib.sha256(raw).hexdigest() != CONFIG["sha256"]:
        raise ValueError("this is not the archive that the page is written for")
    archive, box, out = zipfile.ZipFile(io.BytesIO(raw)), CONFIG["box"], []
    for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
        columns = ["dtime", "lat", "lon", "type"]
        rows = pd.read_csv(archive.open(name), usecols=columns)
        # type 0 is a placeholder of the tracker, not a centre
        rows = rows[rows.type.ne(0) & rows.lat.between(box["south"], box["north"])]
        out.append(rows[rows.lon.between(box["west"], box["east"])])
    rows = pd.concat(out, ignore_index=True)
    rows["time"] = pd.to_datetime(rows.dtime.astype(str), format="%Y%m%d%H")
    rows = rows[rows.time.dt.year.between(*CONFIG["years"])].round({"lat": 2, "lon": 2})
    # a track that goes on in the next month is in both files: its fixes count once
    rows = rows.drop_duplicates(["time", "lat", "lon"]).sort_values("time")
    (HERE / "data").mkdir(exist_ok=True)
    rows[["time", "lat", "lon"]].to_csv(HERE / "data/lows.csv", index=False)
    print(len(rows), "fixes on", rows.time.dt.date.nunique(), "days")
