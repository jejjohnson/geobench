"""Score the maps that two mapping challenges published, beside the published scores.

It needs an environment with xrops (``xrops.metrics.map_scores``) and the records of
``configs/scores/mapping_challenges.yaml`` in ``data/raw/``. Until both are there it is
no stage of ``dvc.yaml``. The stage will be ``mapping_scores_published``::

    pixi run -e geostack python scripts/score_published.py mapping_challenges
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cyclopts
import numpy as np
import xarray as xr
import yaml
from loguru import logger

from geobench.core import record
from geobench.kb.backends.geostack.published_maps import (
    score_against_truth,
    score_along_track,
)
from geobench.scores.published import compare_published


REPOSITORY = Path(__file__).resolve().parent.parent
SCORES = REPOSITORY / "configs" / "scores"
RAW = REPOSITORY / "data" / "raw"
METRICS = REPOSITORY / "results" / "metrics" / "diagnostics"

app = cyclopts.App(help="Compare our scores of published maps with the published ones.")

# what the challenges' files call the coordinates
NAMES = {"longitude": "lon", "latitude": "lat"}


def _sea_level(
    folder: Path, entry: dict[str, Any], box: dict[str, list[float]] | None = None
) -> xr.DataArray:
    # the sum of the variables that make up the sea level [m], at 0 to 360° east
    paths = sorted(folder.glob(entry["files"]))
    if not paths:
        raise FileNotFoundError(f"no {entry['files']} in {folder}")
    parts = []
    for path in paths:
        with xr.open_dataset(path) as opened:
            names = {old: new for old, new in NAMES.items() if old in opened.variables}
            file = opened.rename(names)
            file = file.assign_coords(lon=file["lon"] % 360.0)
            # cut before reading: the truth of 2020a is 11 GB
            for axis, (low, high) in (box or {}).items():
                inside = (file[axis] >= low) & (file[axis] <= high)
                file = file.isel({axis: np.flatnonzero(inside)})
            level = sum(sign * file[name] for name, sign in entry["ssh"].items())
            parts.append(level.load())
    return xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]


def _truth(level: xr.DataArray, benchmark: dict[str, Any]) -> xr.DataArray:
    # the days that are scored
    level = level.sortby(["time", "lat", "lon"])
    level = level.sel(time=slice(*benchmark["days"]))
    if benchmark["reference"].get("daily_mean"):
        level = level.resample(time="1D").mean()
    return level.transpose("time", "lat", "lon")


def _track(level: xr.DataArray, benchmark: dict[str, Any]) -> xr.Dataset:
    # the points of the altimeter that are scored
    axes = {name: ("points", level[name].values) for name in ("time", "lat", "lon")}
    points = xr.Dataset({"ssh": ("points", level.values)}, coords=axes)
    first, last = (np.datetime64(day, "D") for day in benchmark["days"])
    days = points["time"].values.astype("datetime64[D]")
    inside = (days >= first) & (days <= last)
    for axis, (low, high) in benchmark["box"].items():
        inside &= ((points[axis] >= low) & (points[axis] <= high)).values
    return points.isel(points=inside)


@app.default
def score(name: str = "mapping_challenges") -> None:
    """Write ``results/metrics/diagnostics/<name>.json``.

    Args:
        name: The name of its file in ``configs/scores``.

    Raises:
        FileNotFoundError: If a record is not in ``data/raw``.
    """
    entry = yaml.safe_load((SCORES / f"{name}.yaml").read_text())
    metrics = score_all(entry, RAW)
    record.write_metrics(METRICS / f"{name}.json", metrics)


def score_all(entry: dict[str, Any], raw: Path) -> dict[str, float]:
    """The metrics of every set of maps, as ``<maps>.<score>`` keys.

    Args:
        entry: A file of ``configs/scores`` with its published scores.
        raw: The folder that holds a folder for each record.
    """
    metrics: dict[str, float] = {}
    for key, benchmark in entry["benchmarks"].items():
        folder = raw / benchmark["record"]
        against_truth = benchmark["against"] == "truth"
        box = benchmark["box"] if against_truth else None
        reference = _sea_level(folder, benchmark["reference"], box)
        scored = (_truth if against_truth else _track)(reference, benchmark)
        scorer = score_against_truth if against_truth else score_along_track
        for name, maps in entry["maps"].items():
            if maps["benchmark"] != key:
                continue
            level = _sea_level(folder, maps).sortby(["time", "lat", "lon"])
            found = scorer(level.transpose("time", "lat", "lon"), scored)
            compared = compare_published(found, maps["published"], entry["tolerances"])
            metrics |= {f"{name}.{score}": value for score, value in compared.items()}
            told = ", ".join(
                f"{score} {found[score]:.3g} (published {value:g})"
                for score, value in maps["published"].items()
            )
            agrees = compared["within_tolerance"] == 1.0
            logger.info(f"{name}: {told}{'' if agrees else '  <- differs'}")
    return metrics


if __name__ == "__main__":
    app()
