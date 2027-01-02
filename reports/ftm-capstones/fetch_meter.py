"""What 35.5 needs of Stanford's metered tests of 2021 and 2022: the teams' rates with the
bars that they claimed, and HRRR's wind at each pass of Sentinel-2. Not a stage: `data.dvc`
holds what it wrote.

`python fetch_meter.py <folder>` reads clones of the two repositories of the settings,
side by side in a folder, each at its commit."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fetch_weather import HERE, hrrr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def table(folder, test):
    """One of the tests' tables, from a clone at the commit of the settings."""
    rule = CONFIG["tests"][test]
    clone = Path(folder) / rule["url"].rsplit("/", 1)[1]
    at = subprocess.check_output(["git", "-C", clone, "rev-parse", "HEAD"], text=True)
    if at.strip() != rule["commit"]:
        raise SystemExit(f"{clone} isn't at {rule['commit']}")
    return pd.read_csv(clone / rule["file"])


def claims(d, test):
    """A row for each rate that a team gave: the meter's, its own, and its 1-sigma bar."""
    names = CONFIG["tests"][test]["columns"]
    number = lambda name: pd.to_numeric(d[name], errors="coerce")
    said = number("FacilityEmissionRate")
    low, high = (number(f"FacilityEmissionRate{n}") for n in ("Lower", "Upper"))
    alone = number("UncertaintyType")  # one team writes its error here, in kg/h
    low, high = np.minimum(low, high), np.maximum(low, high)  # one team swaps them
    bare = (low.isna() | high.isna() | (high < said)) & (alone > 1)
    low, high = (x.mask(bare, said + s * alone) for x, s in ((low, -1), (high, 1)))
    out = pd.DataFrame(
        dict(
            test=test,
            stage=d["UnblindingStage"],
            team=d["Team"],
            satellite=d["Satellite"],
            time=pd.to_datetime(d[names["time"]], utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M"
            ),
            rate=number(names["rate"]),
            said=said,
            low=low,
            high=high,
            brackets=d["Team"].isin(CONFIG["brackets"]),
        )
    )
    out = out[(out.said > 0) & (out.rate > 0) & (out.high > out.said)]
    return out[out.low < out.said].round(1)


def wind(job):
    """HRRR's wind at 10 m in the cell of a site, in the two hours around a pass."""
    site, when = job
    hour = np.datetime64(when, "h")
    rows = []
    for h in (hour, hour + 1):
        got = hrrr(str(h), CONFIG["sites"][site])
        near = np.hypot(
            got["latitude"] - CONFIG["sites"][site][0],
            (got["longitude"] - CONFIG["sites"][site][1])
            * np.cos(np.radians(CONFIG["sites"][site][0])),
        )
        at = np.unravel_index(near.argmin(), near.shape)
        rows.append([float(got[k][at]) for k in ("east", "north")])
    return dict(site=site, when=when, winds=rows)


if __name__ == "__main__":
    both = [claims(table(sys.argv[1], t), t) for t in CONFIG["tests"]]
    pd.concat(both).to_csv(HERE / "data/claims.csv", index=False)
    jobs = [(site, t) for site, times in CONFIG["passes"].items() for t in times]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(wind, jobs))
    (HERE / "data/meter_winds.json").write_text(json.dumps(rows, indent=1) + "\n")
