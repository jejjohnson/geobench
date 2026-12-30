"""The plumes over the Permian Basin, on a clock that only runs while an aircraft flies.

A plume's name holds the second at which its flight strip began. So the strips are put one
after the other, each as long as the time until the next one began, and the plumes of a
strip are spread over it at random.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.looks import scene_time


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
RAW = HERE.parents[1] / "data/raw"
RANGE = CONFIG["range"]
ENDS = [RANGE[0], RANGE[-1]]


def clocked(plumes: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plumes and strips, in the order of the flights, with hours in the air.

    Args:
        plumes: A row for each plume, with the name of its strip and its rate   [kg/h].
        seed: Of the places of the plumes in their strips.

    Returns:
        The plumes with their time ``hour`` and the numbers of their strip and flight, and
        the strips with where they begin, how long they take and how many plumes they saw.
    """
    strips = pd.DataFrame({"strip": plumes.strip.unique()})
    strips["aircraft"] = strips.strip.str[:3]
    strips["began"] = [scene_time(name) for name in strips.strip]
    strips["flight"] = strips.strip.str[:11]
    strips = strips.sort_values(["began", "strip"], ignore_index=True)
    # flights in the order in which they began, and their strips together
    order = {f: k for k, f in enumerate(strips.flight.unique())}
    strips["flight_id"] = strips.flight.map(order)
    strips = strips.sort_values(["flight_id", "began"], ignore_index=True)
    wait = -strips.groupby("flight_id").began.diff(-1).dt.total_seconds() / 3600
    whole = wait <= CONFIG["longest"] / 60
    usual = wait[whole].groupby(strips.aircraft).median()
    strips["hours"] = wait.where(whole, strips.aircraft.map(usual))
    strips["from"] = strips.hours.cumsum() - strips.hours
    place = {name: k for k, name in enumerate(strips.strip)}
    plumes = plumes.assign(strip_id=plumes.strip.map(place))
    inside = np.random.default_rng(seed).random(len(plumes))
    at = strips.iloc[plumes.strip_id]
    plumes["hour"] = at["from"].to_numpy() + inside * at.hours.to_numpy()
    for name in ("flight_id", "aircraft", "began"):
        plumes[name] = at[name].to_numpy()
    plumes = plumes.sort_values("hour", ignore_index=True)
    strips["plumes"] = np.bincount(plumes.strip_id, minlength=len(strips))
    return plumes, strips


def flights_of(years: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The plumes and strips of ``2019`` or of ``2020_2021``."""
    table = pd.read_csv(RAW / f"permian_plumes/flights_{years}.csv")
    plumes = pd.DataFrame(
        {
            "strip": table.candidate_id.str[:18],
            "source": table.source_id,
            "rate": table.qplume,
            "east": table.plume_lon,
            "north": table.plume_lat,
        }
    )
    return clocked(plumes, CONFIG["seed"])


def windy_flights() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The plumes and strips of spring 2024, with the wind, the mass and the length."""
    paths = sorted((RAW / "permian_looks").glob("plume_download_*.csv"))
    table = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("plume_id")
    table = table[table.status.isin(CONFIG["kept"])].dropna(subset="emission_auto")
    plumes = pd.DataFrame(
        {
            "strip": table.plume_id.str[:18],
            "rate": table.emission_auto,
            "wind": table.wind_speed_avg_auto,
            "mass": table.ime,
            "length": table.fetch,
            "east": table.plume_longitude,
            "north": table.plume_latitude,
        }
    )
    return clocked(plumes, CONFIG["seed"])
