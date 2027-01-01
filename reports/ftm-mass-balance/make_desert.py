"""Writes `fits/desert.npz` and `fits/published.json`: the desert of chapter 12 as the
filter of chapter 13 reads it, and the plumes that were published there."""

import json
import sys

import numpy as np
from balance import HERE


REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # chapter 13: scene and filter

from hunt import Scene, even, weigh
from scene import read_scene


if __name__ == "__main__":
    scene = Scene("desert")
    flat = even(scene.ln, scene.clean)
    pixels = flat[scene.clean]
    weights, _ = weigh(np.cov(pixels.T), scene.faint)
    with np.load(REPORTS / "ftm-learned-detectors/ground/beside.npz") as f:
        outline = f["mask"]
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/desert.npz",
        reading=((flat - pixels.mean(0)) @ weights).astype("float32"),  # ppm m
        clean=scene.clean,
        outline=outline,
        size=scene.size,  # m
        unit=scene.unit,  # kg m-2 in 1 ppm m
        gas=np.r_[0, scene.gas],  # ppm m, and what the filter reads of it
        reads=np.r_[0, scene.kept @ weights],
    )
    data = read_scene("desert", 2110, 2120)
    told = {p["plume_id"][-1]: p for p in json.loads(data.attrs["plumes"])}
    plumes = [
        {k: p[k] for k in ("name", "row", "column", "rate", "spread", "mass")}
        | {
            "fetch": told[p["name"]]["fetch"],
            "wind": told[p["name"]]["wind_speed_avg"],
            "wind_spread": told[p["name"]]["wind_speed_std"],
            "from": told[p["name"]]["wind_direction_avg"],
        }
        for p in scene.published
    ]
    (HERE / "fits/published.json").write_text(json.dumps(plumes, indent=1))
