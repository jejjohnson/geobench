"""Make `data/`: a year of ground hum on Santa Barbara Island and of wave heights around it, without an account.

    PYTHONPATH=src uv run --no-project --python 3.13 --with numpy --with pyyaml --with obspy --with pandas python reports/gp-island-hum/fetch_data.py

- `hum.npz`: `power`, one number a minute of 2021 (UTC), the mean power of the ground's motion between 0.25 and
  0.35 Hz (counts squared, NaN where the record has a hole). From channel LHZ of station CI.SBI, one sample a
  second, in the open archive of the Southern California Earthquake Data Center (27 MB of daily files).
- `waves.csv`: significant wave height (m) of four of NOAA's buoys on every hour of 2021, from the ERDDAP server of
  CoastWatch: 46025 (Santa Monica Basin), and 46221, 46222 and 46086 as its neighbours.
"""

import datetime
import io
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import obspy
import pandas as pd

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
ARCHIVE = "https://scedc-pds.s3.amazonaws.com/continuous_waveforms"
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/cwwcNDBCMet.csvp"
YEAR, DAYS, MINUTE = CONFIG["year"], CONFIG["days"], 60
BUOYS = CONFIG["buoys"]
BAND = CONFIG["band"]  # Hz


def one_day(day):
    """The day's file, or None if the archive has none."""
    date = datetime.date(YEAR, 1, 1) + datetime.timedelta(day)
    url = f"{ARCHIVE}/{date:%Y}/{date:%Y}_{date:%j}/CISBI__LHZ___{date:%Y%j}.ms"
    try:
        with urllib.request.urlopen(url, timeout=120) as answer:
            return obspy.read(io.BytesIO(answer.read()))
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            return None
        raise


def ground():
    """The motion of the ground at every second of the year, NaN in the holes."""
    motion, start = np.full(DAYS * 86400, np.nan), obspy.UTCDateTime(YEAR, 1, 1)
    with ThreadPoolExecutor(16) as pool:
        for stream in pool.map(one_day, range(DAYS)):
            for trace in stream or ():
                first = round(trace.stats.starttime - start)
                values = trace.data.astype(float)[max(0, -first) :]
                first = max(first, 0)
                values = values[: len(motion) - first]
                motion[first : first + len(values)] = values
    return motion


def power(motion):
    """Mean power in the band, a number for each minute."""
    pieces, time = motion.reshape(-1, MINUTE), np.arange(MINUTE) - (MINUTE - 1) / 2
    pieces = pieces - pieces.mean(1, keepdims=True)
    pieces = pieces - np.outer(pieces @ time, time) / (
        time @ time
    )  # without its straight line
    waves = np.abs(np.fft.rfft(pieces * np.hanning(MINUTE + 1)[:-1], axis=1)) ** 2
    frequency = np.fft.rfftfreq(MINUTE)
    inside = (frequency > BAND[0] - 1e-9) & (frequency < BAND[1] + 1e-9)
    found = waves[:, inside].mean(1)
    return np.where(found > 0, found, np.nan)


def heights():
    every = pd.date_range(
        f"{YEAR}-01-01", f"{YEAR + 1}-01-01", freq="h", inclusive="left"
    )
    table = pd.DataFrame(index=every.rename("time"))
    for buoy in BUOYS:
        wanted = f'time,WVHT&station="{buoy}"&time>={YEAR}-01-01&time<{YEAR + 1}-01-01'
        with urllib.request.urlopen(
            f"{SERVER}?{urllib.parse.quote(wanted, safe='=&,')}", timeout=120
        ) as answer:
            rows = pd.read_csv(answer)
        rows.columns = ["time", "height"]
        rows["time"] = pd.to_datetime(rows["time"]).dt.tz_localize(None).dt.round("h")
        table[buoy] = (
            rows.dropna().groupby("time")["height"].mean().round(2).reindex(every)
        )
    return table


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    found = power(ground()).astype("float32")
    np.savez_compressed(HERE / "data/hum.npz", power=found)
    table = heights()
    table.to_csv(HERE / "data/waves.csv")
    print(np.isfinite(found).sum(), "minutes;", table.notna().sum().to_dict(), "hours")
