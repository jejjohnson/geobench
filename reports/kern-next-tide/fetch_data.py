"""A year of sea level at San Francisco, from the web into `data/tide.npz`.

    PYTHONPATH=src uv run --no-project --with numpy,pyyaml python reports/kern-next-tide/fetch_data.py

A minute. Run once; DVC keeps the result. The source is NOAA's verified hourly water level (National Ocean Service), from CoastWatch's
public server (no login).
"""

import datetime as dt
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/nosCoopsWLV60.csv?"
PIECE = dt.timedelta(days=30)


def piece(first):
    """Thirty days: the hours since the start and the heights [m]."""
    last = first + PIECE - dt.timedelta(hours=1)
    asked = (
        f'time,waterLevel&stationID="{CONFIG["station"]}"&datum="MSL"'
        f"&time>={first:%Y-%m-%dT%H:%M:%SZ}&time<={last:%Y-%m-%dT%H:%M:%SZ}"
    )
    with urlopen(SERVER + quote(asked, safe="=&,"), timeout=120) as answer:
        rows = [r.split(",") for r in answer.read().decode().split()[2:]]
    return [
        (dt.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ"), float(v)) for t, v in rows
    ]


if __name__ == "__main__":
    start = dt.datetime.fromisoformat(CONFIG["first"])
    rows = sum((piece(start + i * PIECE) for i in range(CONFIG["pieces"])), [])
    hours = np.array([(t - start).total_seconds() / 3600 for t, _ in rows])
    height = np.full(CONFIG["pieces"] * 30 * 24, np.nan)
    height[hours.astype(int)] = [v for _, v in rows]
    height = height[:: CONFIG["every"]]
    assert np.isfinite(height).all()
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/tide.npz",
        day=np.arange(len(height)) * CONFIG["every"] / 24,
        height=height,
    )
    print(len(height), "heights, spread", height.std().round(3), "m")
