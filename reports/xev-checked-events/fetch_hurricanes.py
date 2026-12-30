"""Every hurricane of the Atlantic since the satellites, with the moment it became one, from NOAA's IBTrACS. Run by hand: the result is `data/hurricanes.csv`, kept by DVC.

    cd reports/xev-checked-events && env PYTHONPATH=../../src:../xev-atlantic-landfalls uv run python fetch_hurricanes.py

It's the file that `../xev-atlantic-landfalls` takes the landfalls from.
"""

import hashlib
import io
import sys
from pathlib import Path

from fetch_data import CONFIG as SOURCE, TRACKS, tracks

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


if __name__ == "__main__":
    # a copy that is already here can be given by its path
    raw = Path(sys.argv[1]).read_bytes() if sys.argv[1:] else download(TRACKS)
    if hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        print("NOAA has rewritten the file since", SOURCE["retrieved"])
    fixes = tracks(io.BytesIO(raw)).sort_values("time")
    storms = fixes[fixes.season >= CONFIG["first"]].groupby("SID")
    table = storms.agg(
        time=("time", "first"),
        season=("season", "first"),
        name=("NAME", "first"),
        wind=("wind", "max"),
    )
    table["name"] = table.name.str.title().replace("Unnamed", "")
    table["wind"] = table.wind.astype(int)
    (HERE / "data").mkdir(exist_ok=True)
    table.sort_values("time").to_csv(HERE / "data/hurricanes.csv", index=False)
    print(len(table), "hurricanes")
