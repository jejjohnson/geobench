"""The looks of a satellite at 151 landfills, a row for each look."""

import numpy as np
import pandas as pd
from site_record import HERE


def all_looks():
    """Each look with its time, if it saw a plume, the sum of its plumes in t/h with the
    error, the wind in m/s, and the place and the hour of the Sun there."""
    table = pd.read_csv(HERE / "data/landfills.csv", parse_dates=["date"])
    table = table.rename(
        columns={
            "site_ID": "site",
            "obs_ID": "look",
            "Q_t_per_hr": "rate",
            "Q_error_t_per_hr": "error",
            "wind_speed_m_per_s": "wind",
        }
    )
    table["seen"] = table.rate > 0
    place = table[table.seen].groupby("site")[["lat", "lon"]].median()
    looks = table.groupby(["site", "look"]).agg(
        when=("date", "first"),
        seen=("seen", "any"),
        rate=("rate", "sum"),
        error=("error", lambda e: np.sqrt((e**2).sum())),
        wind=("wind", "max"),
    )
    looks = looks.reset_index().join(place, on="site")
    clock = looks.when.dt.hour + looks.when.dt.minute / 60
    looks["sun"] = (clock + looks.lon / 15) % 24
    looks["days"] = (looks.when - looks.when.min()).dt.total_seconds() / 86400
    return looks.sort_values(["site", "when"], ignore_index=True)
