"""The wettest day of each month at the gauges round València, from AEMET's table in the project's storage. Run by hand: the result is `data/rain.csv`, kept by DVC.

    cd reports/xev-seven-cases && env PYTHONPATH=../../src uv run python fetch_rain.py

The AZURE_STORAGE_* variables have to be set (`.env.example`).
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


if __name__ == "__main__":
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    table = table[table.year.between(*CONFIG["years"]) & table.precipitation_max.notna()]
    away = np.hypot(*local_map(table.lat, table.lon, CONFIG["centre"]).T)
    table = table.assign(away=away.round(1))[away < CONFIG["reach"]]
    months = table.groupby("station_id").year.transform("size")
    table = table[months >= CONFIG["months"]]
    kept = ["station_id", "name", "lat", "lon", "altitude", "away", "year", "month", "precipitation_max", "precipitation_max_day"]
    table[kept].sort_values(["station_id", "year", "month"]).to_csv(HERE / "data/rain.csv", index=False)
    print(table.station_id.nunique(), "gauges,", len(table), "months")
