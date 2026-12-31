"""The eruptions of Old Faithful from 1 to 15 August 1985 (Azzalini and Bowman 1990). Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-old-faithful-gaps && env PYTHONPATH=../../src uv run python fetch_data.py

`eruptions.csv` has a row for each eruption: the minutes since the one before, and how many minutes it lasted.
"""

import hashlib
import io
from pathlib import Path

import pandas as pd

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)

if __name__ == "__main__":
    raw = download(CONFIG["source"])
    if hashlib.sha256(raw).hexdigest() != CONFIG["sha256"]:
        raise ValueError("the file isn't the one that the page was written with")
    table = pd.read_csv(io.BytesIO(raw))
    (HERE / "data").mkdir(exist_ok=True)
    table[["waiting", "duration"]].round(3).to_csv(
        HERE / "data/eruptions.csv", index=False
    )
