"""The looks of an aircraft at the methane sources of the Permian Basin, a row for each source.

A look is a scene that covers a source. It saw the source when one of the source's plumes
that the authors kept lies in that scene. Most looks saw nothing, and these are in the
table too.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.looks import scene_time

HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
RAW = HERE.parents[1] / "data/raw/permian_looks"
RANGE = CONFIG["range"]
ENDS = [RANGE[0], RANGE[-1]]


class Panel(NamedTuple):
    """The looks as a table, filled up with empty places: (source, look)."""

    days: np.ndarray  # since the first look of all
    seen: np.ndarray
    log_rate: np.ndarray  # [log kg/h], nan where nothing was seen or no rate is known
    log_wind: np.ndarray  # over the reference wind
    real: np.ndarray  # False where a place is empty


def between(values):
    """The quantiles of the pages' ranges, over the first axis."""
    return np.quantile(values, RANGE, axis=0).round(5).T.tolist()


def kept_plumes() -> pd.DataFrame:
    """The plumes that the authors kept, by the scene in which they lie."""
    paths = sorted(RAW.glob("plume_download_*.csv"))
    table = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("plume_id")
    table = table[table.status.isin(CONFIG["kept"])].set_index("plume_id")
    return table.assign(strip=table.index.str.rsplit("-", n=1).str[0])


def all_looks() -> pd.DataFrame:
    """A row for each look at each source that was seen at least once, in order of time.

    The rate of a look is the sum over the source's plumes in that scene   [kg/h], and nan
    if one of them has no rate. The wind is the middle one of all plumes in the scene's
    flight strip   [m/s].
    """
    plumes = kept_plumes()
    # a scene is named <strip>p<part of the strip>
    wind = plumes.groupby(plumes.strip.str[:18]).wind_speed_avg_auto.median()
    listed = json.loads((RAW / "sources_2024_perm.json").read_text())["features"]
    near = f"{CONFIG['grouped_within_m']}m"
    rows = []
    for source in (s for s in listed if s["id"].split("_")[2] == near):
        its = source["properties"]
        mine = plumes.loc[[p for p in its["plume_ids"] if p in plumes.index]]
        rate = mine.groupby("strip").emission_auto.agg(lambda q: q.sum(skipna=False))
        # a few scenes have no name
        names = {n.split(":")[1] for n in its["observation_scenes_names"] if n}
        east, north = source["geometry"]["coordinates"][:2]
        rows += [
            (
                its["cluster_id"],
                east,
                north,
                s,
                scene_time(s),
                s in rate.index,
                rate.get(s),
            )
            for s in names
        ]
    columns = ["source", "east", "north", "scene", "when", "seen", "rate"]
    table = pd.DataFrame(rows, columns=columns)
    table["rate"] = table.rate.astype(float)
    table["wind"] = table.scene.str[:18].map(wind)
    table = table[table.groupby("source").seen.transform("any")]
    table = table.sort_values(["source", "when", "scene"], ignore_index=True)
    table["source"] = table.groupby("source").ngroup()
    table["days"] = (table.when - table.when.min()).dt.total_seconds() / 86400
    return table


def panel(table: pd.DataFrame) -> Panel:
    """The same looks as arrays, for a filter that runs over all sources at once."""
    place = table.groupby("source").cumcount().to_numpy()
    of = table.source.to_numpy()
    shape = (of.max() + 1, place.max() + 1)

    def spread(values, empty):
        out = np.full(shape, empty)
        out[of, place] = values
        return out

    return Panel(
        spread(table.days, 0.0),
        spread(table.seen, False),
        spread(np.log(table.rate), np.nan),
        spread(np.log(table.wind / CONFIG["reference_wind"]), 0.0),
        spread(True, False),
    )


def parts(table: pd.DataFrame) -> np.ndarray:
    """The part of the basin of each source, from west to east, with about as many looks each."""
    by = table.groupby("source").agg(east=("east", "first"), looks=("seen", "size"))
    order = np.argsort(by.east.to_numpy(), kind="stable")
    before = np.cumsum(by.looks.to_numpy()[order]) - 0.5 * by.looks.to_numpy()[order]
    out = np.empty(len(by), int)
    out[order] = (before * CONFIG["parts"] / before[-1].clip(by.looks.sum())).astype(
        int
    )
    return out


def close_pairs(table: pd.DataFrame) -> pd.DataFrame:
    """Each look with the next one at the same source, if it comes within minutes."""
    after = table.groupby("source").shift(-1)
    pairs = table.assign(
        gap=(after.days - table.days) * 24 * 60,
        seen_next=after.seen,
        rate_next=after.rate,
        wind_next=after.wind,
    )
    pairs = pairs[pairs.gap <= CONFIG["minutes_apart"]]
    return pairs.assign(seen_next=pairs.seen_next.astype(bool))
