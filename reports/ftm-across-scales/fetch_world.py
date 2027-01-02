"""Writes `data/regions.csv` and `data/countries.csv`: what stands in the regions that
satellites have surveyed and in every country that makes oil or gas, cut from files that
were downloaded by hand into one folder. Not a stage: one file is 3.8 GB.

- `ogim.gpkg`: the Oil and Gas Infrastructure Mapping database v3.1, zenodo.org/records/24505991
- `supplementary-data-and-results.geojson`: 76 regions with what Tanager-1, TROPOMI and
  MethaneSAT see there, Conrad 2026, zenodo.org/records/23984653
- `owid-energy-data.csv`: oil and gas output by country, Our World in Data, from the
  Energy Institute's review, github.com/owid/energy-data

Run it in this folder with `PYTHONPATH=../../src uv run --locked --with shapely python
fetch_world.py FOLDER`.
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from field import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
YEAR, SMALL = CONFIG["year"], CONFIG["small"]
TWH = 3.6e-3  # EJ
MCF_A_BARREL = 6  # thousand cubic feet of gas with the energy of a barrel of oil
LAYERS = dict(
    compressors=("Natural_Gas_Compressor_Stations", "1"),
    plants=("Gathering_and_Processing", "1"),
    flares=("Natural_Gas_Flaring_Detections", f"MMCF_{YEAR} > 0"),
)
SAID = {  # a name in the survey: our column
    "PRODUCTION: Gas [EJ/a]": "gas",
    "PRODUCTION: Oil [EJ/a]": "oil",
    "TAN: Number of valid scenes": "scenes",
    "TAN: Super-emissions [Gg/a]": "large",
    "TROPOMI: Total Emissions [Gg/a]": "tropomi",
    "MSAT: Total Emissions [Gg/a]": "methanesat",
}


def number(text):
    """The middle, the low and the high end of `12 (10/15)`; nothing for words."""
    found = re.match(r"([\d.,]+)\s*(?:\(([\d.,]+)/([\d.,]+)\))?", str(text))
    return [float(v.replace(",", "")) if v else np.nan for v in found.groups()] if found else [np.nan] * 3  # fmt: skip


def entries(base):
    """Every site of each layer: where it is, in which country, and the gas a flare burns.
    Wells with a known output are in the United States only, in two kinds by their size."""
    out = {}
    each = f"(OIL_BBL + GAS_MCF / {MCF_A_BARREL}) / 365.0"
    for name, which in (("small", f"<= {SMALL}"), ("wells", f"> {SMALL}")):
        rows = base.execute(
            "select COUNTRY, LATITUDE, LONGITUDE, 0 from Oil_and_Natural_Gas_Production "
            f"where {each} > 0 and {each} {which}"
        ).fetchall()
        out[name] = pd.DataFrame(rows, columns=["country", "lat", "lon", "burnt"])
    for name, (layer, which) in LAYERS.items():
        burnt = f"MMCF_{YEAR}" if name == "flares" else "0"
        rows = base.execute(
            f'select COUNTRY, LATITUDE, LONGITUDE, {burnt} from "{layer}" where {which}'
        ).fetchall()
        out[name] = pd.DataFrame(rows, columns=["country", "lat", "lon", "burnt"])
    return out


def main(folder):
    """Both tables."""
    with sqlite3.connect(f"file:{folder / 'ogim.gpkg'}?mode=ro", uri=True) as base:
        sites = entries(base)
    rows = []
    text = (folder / "supplementary-data-and-results.geojson").read_text()
    for region in json.loads(text)["features"]:
        said = region["properties"]
        row = dict(name=said["ROI: Name"], kind=said["ROI: Type"], iso=said["ROI: ISO Country Code(s)"])  # fmt: skip
        for key, column in SAID.items():
            middle, low, high = number(said[key])
            row[column] = middle
            if np.isfinite(low):
                row |= {f"{column}_low": low, f"{column}_high": high}
        row["sure"] = said["TROPOMI: Confidence"]
        row["large_sure"] = said["TAN: Confidence"]
        shape = shapely.make_valid(shapely.geometry.shape(region["geometry"]))
        west, south, east, north = shape.bounds
        row |= dict(lat=shape.centroid.y, lon=shape.centroid.x)
        shapely.prepare(shape)
        for name, s in sites.items():
            near = s[s.lat.between(south, north) & s.lon.between(west, east)]
            inside = near[shapely.contains_xy(shape, near.lon, near.lat)]
            row[name] = len(inside)
            if name == "flares":
                row["burnt"] = inside.burnt.sum() / 1e3  # billion cubic feet
        rows.append(row)
    (HERE / "data").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(
        HERE / "data/regions.csv", index=False, float_format="%.5g"
    )
    made = pd.read_csv(folder / "owid-energy-data.csv")
    made = made[
        made.iso_code.notna()
        & (made.year <= YEAR)
        & (made.year >= YEAR - CONFIG["back"])
    ]
    made = made.sort_values("year")[["country", "iso_code", "year", "gas_production", "oil_production"]]  # fmt: skip
    made = made.dropna(subset=["gas_production", "oil_production"], how="all")
    made = made.groupby("iso_code").last().reset_index().fillna(0)
    made = made.assign(gas=made.gas_production * TWH, oil=made.oil_production * TWH)
    made = made[made.gas + made.oil > 0]
    burnt = sites["flares"].groupby("country").agg(burnt=("burnt", "sum"), flares=("burnt", "size"))  # fmt: skip
    burnt.to_csv(HERE / "data/flares.csv", float_format="%.5g")
    made[["country", "iso_code", "year", "gas", "oil"]].to_csv(
        HERE / "data/countries.csv", index=False, float_format="%.5g"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
