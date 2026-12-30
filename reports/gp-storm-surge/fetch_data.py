"""The depth of the northwestern Gulf of Mexico. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

One public source, no login: ETOPO1 (NOAA, one arc minute), from the ERDDAP server of NOAA CoastWatch.
"""

import urllib.parse
import urllib.request
from pathlib import Path

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"

if __name__ == "__main__":
    ask = "altitude" + "".join(
        f"[({low}):1:({high})]" for low, high in (CONFIG["lat"], CONFIG["lon"])
    )
    (HERE / "data").mkdir(exist_ok=True)
    raw = urllib.request.urlopen(
        f"{SERVER}?{urllib.parse.quote(ask, safe='():')}", timeout=120
    ).read()
    (HERE / "data/etopo.nc").write_bytes(raw)
    print(len(raw), "bytes")
