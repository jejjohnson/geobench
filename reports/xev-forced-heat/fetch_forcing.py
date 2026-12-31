"""The radiative forcing of each year since 1750. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-forced-heat && env PYTHONPATH=../../src uv run python fetch_forcing.py

The Indicators of Global Climate Change 2025 publish it, under CC BY 4.0 (doi:10.5281/zenodo.21494229).
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent


if __name__ == "__main__":
    content = download(CONFIG["url"])
    found = hashlib.sha256(content).hexdigest()
    if found != CONFIG["sha256"]:
        raise ValueError(f"the forcing has changed: its sha256 is {found}")
    table = pd.read_csv(io.BytesIO(content), index_col=0)
    table.index = pd.Index(np.floor(table.index).astype(int), name="year")
    kept = table[["CO2", "anthro", "aerosol", "solar", "volcanic", "total"]]
    (HERE / "data").mkdir(exist_ok=True)
    kept.round(4).to_csv(HERE / "data/forcing.csv")
    print(kept.iloc[[0, 200, -1]], len(kept))
