"""What the air of the whole planet held, year by year. Run by hand: the result is `data/`, kept by DVC.

    cd reports/ftm-planet-boxes && env PYTHONPATH=../../src uv run python fetch_planet.py

`planet.csv` has a row for each year from 1750 to 2025 and a column for each record.
"""

import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import scipy.io
from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
YEARS = pd.RangeIndex(1750, 2026, name="year")
SECTORS = {  # EDGAR's codes, by what makes the methane
    "fossil": ("1.A", "1.B", "2."),
    "livestock": ("3.A",),
    "rice": ("3.C.7",),
    "waste": ("4.",),
}


def got(name, more=""):
    return download(CONFIG[name]["url"] + more)


def yearly(time, values):
    """Means over the calendar years that have enough months."""
    year = pd.Series(np.asarray(values, float)).groupby(np.floor(time).astype(int))
    mean, count = year.mean(), year.count()
    return mean[count >= CONFIG["fewest"]]


def globe():
    """The planet's mean of four gases, and the forcing of three."""
    air = pd.read_csv(io.BytesIO(got("concentrations")), index_col="time")
    names = {"CH4": "ch4", "CO2": "co2", "N2O": "n2o", "CH3CCl3": "mcf", "SF6": "sf6"}
    out = air[list(names)].rename(columns=names)
    push = pd.read_csv(io.BytesIO(got("forcing")))
    push = push.set_index(["percentile", "time"])
    for which in push.index.levels[0]:
        out[f"erf_ch4_{which}"] = push.loc[which, "CH4"]
    return out


def taps():
    """What the inventories say people and fires let out, Tg of methane a year."""
    with tempfile.NamedTemporaryFile(suffix=".RData") as file:
        file.write(got("inventories"))
        file.flush()
        rows = pyreadr.read_r(file.name)["data_sectors"]
    rows = rows[rows["var"] == "ch4"]
    rows = rows.assign(year=rows.year.astype(int))
    out = {}
    people = rows[
        rows.source.str.startswith("PRIMAP TP") & (rows.sector == CONFIG["everyone"])
    ]
    out["people"] = people.groupby("year").value.sum()
    fires = rows[rows.source.str.startswith("GFED")]
    out["fires"] = fires.groupby("year").value.sum()
    edgar = rows[rows.source.str.startswith("EDGAR")]
    for name, codes in SECTORS.items():
        part = edgar[edgar.sector.str.startswith(codes)]
        out[f"edgar_{name}"] = part.groupby("year").value.sum()
    out["edgar"] = edgar.groupby("year").value.sum()
    return pd.DataFrame(out)


def halves():
    """Methane and its carbon in each hemisphere, and sulphur hexafluoride."""
    out = {}
    for half in ("n", "s"):
        for name, file in dict(ch4="CH4", d13c="d13c-ch4").items():
            table = np.loadtxt(io.BytesIO(got("halves", f"{half.upper()}H_{file}.txt")))
            out[f"{name}_{half}"] = yearly(table[:, 0], table[:, -1])
    lines = got("sf6").decode("latin-1").splitlines()
    table = pd.read_csv(
        io.StringIO("\n".join(v for v in lines if v[:1] != "#")), sep=r"\s+"
    )
    time = table.GML_SF6_YYYY + (table.GML_SF6_MM - 0.5) / 12
    for half in ("n", "s"):
        out[f"sf6_{half}"] = yearly(time.to_numpy(), table[f"GML_{half.upper()}H_SF6"])
    loss = pd.read_csv(io.BytesIO(got("oh")))
    loss = loss[loss["box"] == "global"].set_index("year")
    out["oh_cams"] = loss.L_full_per_yr
    old = scipy.io.loadmat(
        io.BytesIO(got("older")), squeeze_me=True, struct_as_record=False
    )["out"]
    years = pd.RangeIndex(1980, 1980 + len(old.nh_ch4))
    for half in ("n", "s"):
        for name, key in dict(ch4="ch4", d13c="ch4c13", mcf="mcf").items():
            out[f"{name}_{half}_old"] = pd.Series(
                getattr(old, f"{half}h_{key}"), index=years
            )
            out[f"{name}_{half}_old_error"] = pd.Series(
                getattr(old, f"{half}h_{key}_err"), index=years
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    table = pd.concat([globe(), taps(), halves()], axis=1).reindex(YEARS)
    (HERE / "data").mkdir(exist_ok=True)
    table.astype(float).round(5).to_csv(HERE / "data/planet.csv")
    print(table.count().to_string())
