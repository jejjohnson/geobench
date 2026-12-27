"""Three days of sea level in Monterey harbour after each of three tsunamis, from the web into `data/`. Run once; DVC
keeps the result.

    pixi run python reports/gp-ringing-bay/fetch_data.py

Every six minutes, NOAA station 9413450: the verified readings from the ERDDAP server of CoastWatch, without an account.
The tide comes from the 28 days before: ten waves with the known tidal periods are fitted there, and continued.

- `harbour.npz`: for each event `<name>_level` and `<name>_tide`, in cm above mean sea level, and `<name>_start`, the
  time of the first reading.
"""

import io
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap"
EVENTS = {
    "chile": "2010-02-27T06:00:00Z",
    "japan": "2011-03-11T12:00:00Z",
    "tonga": "2022-01-15T10:00:00Z",
}
PERIODS = (
    12.4206,
    12.0,
    12.6583,
    11.9672,
    23.9345,
    25.8193,
    24.0659,
    26.8684,
    6.2103,
    6.1033,
)  # hours


def series(start, stop):
    """The readings on an even six-minute clock, in cm above mean sea level."""
    query = f'time,waterLevel&stationID="9413450"&datum="MSL"&time>={start}&time<{stop}'
    with urllib.request.urlopen(
        f"{SERVER}/nosCoopsWLV6.csvp?{urllib.parse.quote(query, safe=',&=')}",
        timeout=60,
    ) as answer:
        values = pd.read_csv(
            io.BytesIO(answer.read()), index_col=0, parse_dates=True
        ).iloc[:, 0]
    clock = pd.date_range(start, stop, freq="6min", inclusive="left")
    return 100 * values[~values.index.duplicated()].reindex(clock).to_numpy(float)


def waves(hours):
    parts = [np.ones_like(hours)]
    for period in PERIODS:
        parts += [
            np.cos(2 * np.pi * hours / period),
            np.sin(2 * np.pi * hours / period),
        ]
    return np.stack(parts, 1)


if __name__ == "__main__":
    out, clock = {}, "%Y-%m-%dT%H:%M:%SZ"
    for name, start in EVENTS.items():
        first = pd.Timestamp(start)
        before, level = (
            series((first - pd.Timedelta("28D")).strftime(clock), start),
            series(start, (first + pd.Timedelta("3D")).strftime(clock)),
        )
        hours, seen = 0.1 * np.arange(-len(before), 0), np.isfinite(before)
        # a little ridge, since a month hardly tells apart waves of nearly one period
        A = waves(hours[seen])
        weights = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ before[seen])
        tide = waves(0.1 * np.arange(len(level))) @ weights
        print(
            name,
            len(level),
            "holes:",
            np.isnan(level).sum(),
            "left, cm:",
            np.nanstd(before[seen] - A @ weights).round(1),
        )
        out[f"{name}_level"], out[f"{name}_tide"], out[f"{name}_start"] = (
            level.round(1),
            tide.round(1),
            np.array(start),
        )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/harbour.npz", **out)
