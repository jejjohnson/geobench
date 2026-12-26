"""The looks an aircraft took at methane sources, those that saw no plume among them."""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float


@dataclasses.dataclass(frozen=True)
class NextLooks:
    """The looks that come right after one that saw a plume of the same source.

    A source is on the list because it was seen at least once, so all its looks taken
    together overstate how often it is on. A look that follows a sighting does not:
    the source was on the list already, whatever the look saw.

    Args:
        sources: The source looked at.
        longitudes: Where it is   [degree].
        latitudes: Where it is   [degree].
        hours: The time since the look before, which saw a plume   [h].
        seen: 1 where the look saw a plume again.
        looks_so_far: How many looks the source had had, up to that sighting.
        sightings_so_far: How many of those saw a plume.
    """

    sources: np.ndarray
    longitudes: Float[np.ndarray, " look"]
    latitudes: Float[np.ndarray, " look"]
    hours: Float[np.ndarray, " look"]
    seen: Float[np.ndarray, " look"]
    looks_so_far: Float[np.ndarray, " look"]
    sightings_so_far: Float[np.ndarray, " look"]

    def where(self, kept: Bool[np.ndarray, " look"]) -> NextLooks:
        """The looks marked, in the same order."""
        columns = dataclasses.asdict(self)
        return NextLooks(**{name: of[kept] for name, of in columns.items()})


def scene_time(scene: str) -> np.datetime64:
    """When a scene was taken, which its name holds.

    Examples:
        >>> scene_time("GAO20240514t153110p0000")
        np.datetime64('2024-05-14T15:31:10')
    """
    day, clock = scene[3:11], scene[12:18]
    date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    return np.datetime64(f"{date}T{clock[:2]}:{clock[2:4]}:{clock[4:]}")


def _kept_plumes(paths: Iterable[Path], statuses: Sequence[str]) -> set[str]:
    kept = set()
    for path in paths:
        with path.open(newline="") as file:
            rows = csv.DictReader(file)
            kept |= {row["plume_id"] for row in rows if row["status"] in statuses}
    return kept


def read_next_looks(
    folder: str | Path, grouped_within_m: int, statuses: Sequence[str]
) -> NextLooks:
    """The looks that follow a sighting, from the files of the record ``permian_looks``.

    A look saw a source when one of the source's plumes that the authors kept lies in
    its scene.

    Args:
        folder: Where the files are.
        grouped_within_m: The grouping of plumes into sources to read, 250 or 500 m.
        statuses: The marks of the plumes the authors kept.
    """
    folder = Path(folder)
    kept = _kept_plumes(sorted(folder.glob("plume_download_*.csv")), statuses)
    listed = json.loads((folder / "sources_2024_perm.json").read_text())["features"]
    rows = []
    for source in listed:
        # an id reads CH4_1B2_250m_<longitude>_<latitude>?<query>
        if source["id"].split("_")[2] != f"{grouped_within_m}m":
            continue
        properties = source["properties"]
        # a few scenes have no name
        named = filter(None, properties["observation_scenes_names"])
        scenes = sorted({name.split(":")[1] for name in named}, key=scene_time)
        # a plume is named <scene>-<letter>
        with_plume = {p.rsplit("-", 1)[0] for p in properties["plume_ids"] if p in kept}
        seen = [scene in with_plume for scene in scenes]
        so_far = np.cumsum(seen)
        for i, (before, after) in enumerate(itertools.pairwise(scenes)):
            if seen[i]:
                wait = (scene_time(after) - scene_time(before)) / np.timedelta64(1, "h")
                place = source["geometry"]["coordinates"][:2]
                rows.append((source["id"], *place, wait, seen[i + 1], i + 1, so_far[i]))
    sources, *numbers = zip(*rows, strict=True)
    return NextLooks(
        np.array(sources), *(np.array(column, dtype=float) for column in numbers)
    )
