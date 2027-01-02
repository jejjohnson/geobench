"""The leaks of Stanford's satellite test of 2021 and what the teams said of them. Not a
stage: `data.dvc` holds what it wrote.

`python fetch_tests.py <folder>` reads a clone of the repository of the settings, at its
commit, and writes `data/tests.csv`: a row for each leak that a team found, with its first
answer, and the second one after it had been told the wind at the site.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
from chain import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    folder, wanted = Path(sys.argv[1]), CONFIG["repository"]["commit"]
    at = subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"], text=True)
    if at.strip() != wanted:
        raise SystemExit(
            f"{folder} is at {at.strip()}, and the settings ask for {wanted}"
        )
    table = pd.read_csv(folder / CONFIG["file"])
    found = table[table.tc_Classification == "TP"]
    key = ["Satellite", "Team", "Stanford_timestamp"]
    span = CONFIG["average"]
    number = lambda name: pd.to_numeric(found[name], errors="coerce")
    found = found.assign(
        said=number("FacilityEmissionRate"),
        said_wind=number("WindSpeed"),
        rate=number(f"cr_kgh_CH4_mean{span}"),
        wind=number(f"Wind_MPS_mean{span}"),
        meter=number(f"cr_scfh_mean{span}"),
    )
    first, second = (
        found[found.UnblindingStage == stage].set_index(key) for stage in (1, 2)
    )
    both = first[["rate", "meter", "wind", "said", "said_wind"]].join(
        second[["said", "said_wind"]], rsuffix="_told"
    )
    (HERE / "data").mkdir(exist_ok=True)
    both.round(3).sort_index().to_csv(HERE / "data/tests.csv")
