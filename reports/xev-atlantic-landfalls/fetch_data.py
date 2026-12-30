"""The hurricanes that reached the United States, and all the hurricanes of the Atlantic, from NOAA's IBTrACS. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-atlantic-landfalls && env PYTHONPATH=../../src uv run python fetch_data.py

The file has 58 MB and needs no login. NOAA rewrites it a few times a week, and the past seasons change little.
"""

import hashlib
import io
import sys
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
TRACKS = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
NUMBERS = dict(
    wind="USA_WIND",
    lat="USA_LAT",
    lon="USA_LON",
    ahead="LANDFALL",  # km to land, the least until the next fix
    away="DIST2LAND",  # km to land now
)


def tracks(raw):
    """Each fix of each storm while it was a hurricane."""
    table = pd.read_csv(raw, skiprows=[1], dtype=str, keep_default_na=False)
    for name, column in NUMBERS.items():
        table[name] = pd.to_numeric(table[column], errors="coerce")
    table["time"] = pd.to_datetime(table.ISO_TIME)
    table["season"] = table.SEASON.astype(int)
    strong = (table.wind >= CONFIG["hurricane"]) & (table.USA_STATUS == "HU")
    return table[strong & table.season.between(*CONFIG["seasons"])]


def in_the_states(t):
    """Whether a place on the coast is in the contiguous United States."""
    c = CONFIG["coast"]
    bahamas = (t.lon > c["bahamas"]["east_of"]) & (t.lat < c["bahamas"]["south_of"])
    mexico = (t.lon < c["mexico"]["west_of"]) & (t.lat < c["mexico"]["south_of"])
    box = (t.lat >= c["south"]) & t.lon.between(c["west"], c["east"])
    return box & ~bahamas & ~mexico


def by_mark(hurricanes):
    """The fixes that NOAA marks as a landfall."""
    return hurricanes.USA_RECORD == "L"


def by_track(hurricanes):
    """The last fix at sea before the track reaches land."""
    return (hurricanes.ahead == 0) & (hurricanes.away > 0)


def compared(hurricanes):
    """How well the two ways agree in the seasons that have marks: hurricanes with both, with a mark only, and with a track only."""
    h = hurricanes[
        ~hurricanes.season.between(*CONFIG["unmarked"]) & in_the_states(hurricanes)
    ]
    mark, track = set(h.SID[by_mark(h)]), set(h.SID[by_track(h)])
    return len(mark & track), len(mark - track), len(track - mark)


def landfalls(hurricanes):
    """One row a hurricane that reached the United States: the time and place of its first landfall there, and the wind of its strongest."""
    marked, crossed = by_mark(hurricanes), by_track(hurricanes)
    crossed &= hurricanes.season.between(*CONFIG["unmarked"])
    there = hurricanes[(marked | crossed) & in_the_states(hurricanes)]
    there = there.sort_values("time").groupby("SID")
    first = there.first()
    out = pd.DataFrame(
        dict(
            time=first.time,
            season=first.season,
            name=first.NAME.str.title().replace("Unnamed", ""),
            lat=first.lat,
            lon=first.lon,
            wind=there.wind.max().astype(int),
            source=first.USA_RECORD.eq("L").map({True: "mark", False: "track"}),
        )
    )
    return out.sort_values("time")


if __name__ == "__main__":
    # a copy that is already here can be given by its path
    raw = Path(sys.argv[1]).read_bytes() if sys.argv[1:] else download(TRACKS)
    if hashlib.sha256(raw).hexdigest() != CONFIG["sha256"]:
        print("NOAA has rewritten the file since", CONFIG["retrieved"])
    hurricanes = tracks(io.BytesIO(raw))
    seasons = range(CONFIG["seasons"][0], CONFIG["seasons"][1] + 1)
    basin = hurricanes.groupby("season").SID.nunique().reindex(seasons, fill_value=0)
    (HERE / "data").mkdir(exist_ok=True)
    found = landfalls(hurricanes)
    found.to_csv(HERE / "data/landfalls.csv", index=False)
    basin.rename("hurricanes").to_csv(HERE / "data/basin.csv")
    print(len(found), "landfalls,", int(basin.sum()), "hurricanes in the basin")
    print("both, mark only, track only:", *compared(hurricanes))
    print(found[found.source == "track"].to_string())
