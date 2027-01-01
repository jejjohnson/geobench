"""The network of chapter 22 reads the same ground on many days: its finds and its map
of hills for each picture, in `dates/`, and the middle picture of each year, in
`years.npz`."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from archives import squares
from fields import CONFIG as FIELDS, FETCH, looks
from finder import HILL, finds, read, restore
from read_fields import piece
from scipy.special import expit

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def days():
    """Every scene, and the year that it stands for; None for the five more."""
    c = CONFIG
    return {s: y for y, some in c["scenes"].items() for s in some} | dict.fromkeys(
        c["more"]
    )


def fetch(scene, place):
    """Six bands of a piece of the field, (band, row, column), reflectance x 10,000."""
    top, left, bottom, right = place
    day, unit = scene.split("_")[2], FIELDS["unit"]
    folder = "/".join(
        [FETCH["scenes"], CONFIG["folder"], day[:4], str(int(day[4:6])), scene]
    )
    x, y = FETCH["fields"][CONFIG["field"]]["corner"]
    wide = right - left  # the piece is read as squares, one above the other
    corners = [
        (x + unit * left, y - unit * (top + k * wide))
        for k in range(-(-(bottom - top) // wide))
    ]
    parts = squares(folder, FETCH["bands"], corners, wide, unit)
    return np.concatenate(list(parts), 1)[:, : bottom - top]


def shades(light):
    """Reflectance (times 10,000) in 255 steps, even in its logarithm; 0 is no data."""
    low, high = (1e4 * CONFIG["shade"][k] for k in ("low", "high"))
    part = np.log(np.maximum(light, 1) / low) / np.log(high / low)
    return np.where(light > 0, 1 + np.round(254 * np.clip(part, 0, 1)), 0).astype(
        "uint8"
    )


def one(scene, net, place):
    """Read one picture, and keep what the network says. Returns its visible bands."""
    light = fetch(scene, place)
    maps = read(net, looks(light))
    boxes, scores = finds(maps)
    np.savez_compressed(
        HERE / f"dates/{scene}.npz",
        boxes=(boxes + np.tile(place[:2], 2)).astype("float32"),
        scores=scores.astype("float32"),
        hill=np.round(255 * expit(maps[HILL])).astype("uint8"),
        empty=(light == 0).any(0).mean(),
    )
    print(scene, len(boxes), float((light == 0).any(0).mean()), flush=True)
    return light[:3]


if __name__ == "__main__":
    (HERE / "dates").mkdir(exist_ok=True)
    net, place, years = restore(CONFIG["net"]), piece(CONFIG["field"]), {}
    with ThreadPoolExecutor(2) as pool:
        for year, scenes in CONFIG["scenes"].items():
            three = list(pool.map(lambda s: one(s, net, place), scenes))
            years[year] = shades(np.median(three, 0))
        list(pool.map(lambda s: one(s, net, place), CONFIG["more"]))
    np.savez_compressed(HERE / "years.npz", **years)
