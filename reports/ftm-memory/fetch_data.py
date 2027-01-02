"""Writes `data/site.npz`, 71 days of a gas site watched every minute, and
`data/landfills.csv`, a satellite's looks at 151 landfills. Not a stage: `data.dvc` holds
what it wrote."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
MINUTE = 60  # seconds


def read_site(folder):
    """The sensors' readings, the leaks that their owners found in them, and for each
    piece of equipment the minutes in which a leak of it could have been seen."""
    c = CONFIG["site"]
    all_days, week = (rdata.read_rds(folder / c[k]) for k in ("events", "week"))
    names = [str(n) for n in all_days["source.names"]]
    seconds = all_days["spikes"]["time"].to_numpy()
    assert (np.diff(seconds) == MINUTE).all()
    to_minute = lambda s: np.round((np.asarray(s) - seconds[0]) / MINUTE).astype(int)
    event = all_days["spikes"]["events"].to_numpy()
    found = [np.flatnonzero(event == e) for e in np.unique(event[~np.isnan(event)])]
    of = [names.index(str(s)) for s in all_days["loc.est.all.events"]]
    sees = [~np.isnan(all_days["info.list"][n]["events"].to_numpy()) for n in names]
    rate = [
        np.asarray(all_days[k], float)
        for k in (
            "rate.est.all.events",
            "error.lower.all.events",
            "error.upper.all.events",
        )
    ]
    return dict(
        start=seconds[0],  # seconds since 1970
        sources=names,
        reading=np.asarray(all_days["max.obs"], "float32"),  # ppm over the background
        sees=np.array(sees),  # (source, minute)
        first=[f[0] for f in found],  # minutes, of each leak
        last=[f[-1] for f in found],
        earliest=to_minute(all_days["start.bounds"]),
        latest=to_minute(all_days["end.bounds"]),
        source=of,
        rate=rate[0],  # kg/h
        low=rate[1],
        high=rate[2],
        # the one week whose wind is public, and what 1 unit of leak would read there
        week_first=to_minute(week["times"][0]),
        week_wind=np.asarray(week["WS"], "float32"),  # m/s
        week_signal=np.array([week[n].to_numpy().max(1) for n in names], "float32"),
    )


def read_landfills():
    """A row for each plume, and one for each look without any."""
    table = pd.read_csv(CONFIG["landfills"]["table"])
    return table[
        [
            "site_ID",
            "obs_ID",
            "date",
            "lat",
            "lon",
            "Q_t_per_hr",
            "Q_error_t_per_hr",
            "wind_speed_m_per_s",
        ]
    ]


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        c = CONFIG["site"]
        git = ["git", "-C", folder]
        subprocess.run([*git, "init", "-q"], check=True)
        fetch = ["fetch", "-q", "--depth", "1", c["clone"], c["commit"]]
        subprocess.run([*git, *fetch], check=True)
        subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
        np.savez_compressed(HERE / "data/site.npz", **read_site(Path(folder)))
    read_landfills().to_csv(HERE / "data/landfills.csv", index=False)
