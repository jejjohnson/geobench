"""Make `data/`: the year 2023 of NOAA's buoy 42001 in the Gulf of Mexico, without an account.

    pixi run python reports/gp-buoy-day/fetch_data.py

Writes `data/buoy.csv` as the server gives it: the time (UTC), the water temperature (°C) and the wind speed (m/s),
every ten minutes.
"""

import urllib.parse
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/cwwcNDBCMet.csvp"
WANTED = 'time,WTMP,WSPD&station="42001"&time>=2023-01-01&time<2024-01-01'


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with urllib.request.urlopen(
        f"{SERVER}?{urllib.parse.quote(WANTED, safe='=&,')}", timeout=120
    ) as answer:
        table = answer.read()
    (HERE / "data/buoy.csv").write_bytes(table)
    print(table.count(b"\n") - 1, "rows")
