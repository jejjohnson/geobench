"""An orbit of TROPOMI as a picture: the good readings over land, without the stripes of
the camera, cut into tiles that overlap by half."""

import json
import warnings
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
LEAST, STEPS = 1500, 20  # how methane is packed: (ppb - 1500) x 20
COLUMNS = 215  # pixels across the track
WATER = 1  # the last two bits of the surface class: 0 land, 1 water, 2 both, 3 coast


def save(name, numbers):
    """Write `fits/<name>.json`, arrays as lists of four digits."""

    def plain(a):
        if isinstance(a, dict):
            return {str(k): plain(v) for k, v in a.items()}
        if isinstance(a, list | tuple):
            return [plain(v) for v in a]
        if isinstance(a, np.ndarray):
            return plain(a.tolist())
        if isinstance(a, float | np.floating):
            return float(f"{a:.5g}") if np.isfinite(a) else None
        return a.item() if isinstance(a, np.generic) else a

    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(plain(numbers)) + "\n")


def good(d):
    """Which readings of a raw orbit are used: the best class, over land, and north of
    Antarctica."""
    land = (d["surface"] & 3) != WATER
    return (d["qa"] >= CONFIG["quality"]) & land & (d["lat"] > CONFIG["south"])


def put(d, name, ok=None):
    """A field of an orbit on its rows and columns, holes as not-a-number."""
    ok = good(d) if ok is None else ok
    out = np.full(tuple(d["shape"]), np.nan, "f4")
    out[d["row"][ok].astype(int), d["col"][ok].astype(int)] = d[name][ok]
    return out


def near_mean(x, wide):
    """The mean of each pixel and its neighbours in the same row, without the holes."""
    window, seen = np.ones(wide), np.isfinite(x)
    add = lambda a: np.apply_along_axis(np.convolve, 1, a, window, "same")
    return add(np.where(seen, x, 0)) / np.maximum(add(seen.astype(float)), 1)


def without_stripes(x):
    """The picture less the stripe of each column: what it has more than its neighbours
    in the middle reading of a block of rows."""
    c, out = CONFIG["stripes"], x.copy()
    for a in range(0, len(x), c["rows"]):
        block = x[a : a + c["rows"]]
        seen = np.isfinite(block)
        if seen.sum() < c["whole"]:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a column without a reading
            stripe = np.nanmedian(block - near_mean(block, c["wide"]), 0)
        stripe[seen.sum(0) <= c["least"]] = 0
        out[a : a + c["rows"]] = block - np.nan_to_num(stripe)
    return out


def corners(x):
    """The first row and column of each tile with enough readings."""
    c, side = CONFIG["tile"], CONFIG["tile"]["side"]
    total = np.pad(np.isfinite(x).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    rows = np.arange(0, x.shape[0] - side + 1, c["step"])
    columns = np.arange(0, x.shape[1] - side + 1, c["step"])
    columns = np.unique(np.append(columns, x.shape[1] - side))
    at = lambda r, k: total[r][:, k]
    count = at(rows + side, columns + side) - at(rows, columns + side)
    count += at(rows, columns) - at(rows + side, columns)
    r, k = np.nonzero(count >= c["least"] * side**2)
    return np.stack([rows[r], columns[k]], 1)


def tiles(x, at):
    """The pictures at the corners `at`."""
    side = np.arange(CONFIG["tile"]["side"])
    return x[at[:, :1, None] + side[:, None], at[:, 1:, None] + side]


def year(month):
    """The orbits of a month from `data/year/`: a dict each, with the `gas` as a
    picture, its `tile` corners, where they lie, and the `known` plumes in it."""
    d = dict(np.load(HERE / f"data/year/{month}.npz"))
    begin = {k: np.append(0, d[f"{k}_ends"]) for k in ("gas", "tile", "known")}
    for k, orbit in enumerate(d["orbit"]):
        part = {n: slice(b[k], b[k + 1]) for n, b in begin.items()}
        x = np.full((d["rows"][k], COLUMNS), np.nan, "f4")
        p = part["gas"]
        x[d["row"][p], d["col"][p]] = d["gas"][p] / STEPS + LEAST
        here = {n: d[n][part["tile"]] for n in ("tile", "north", "east")}
        yield dict(
            orbit=int(orbit),
            start=str(d["start"][k]),
            gas=x,
            known=d["known"][part["known"]],
            **here,
        )


def months():
    """The months that `data/year/` holds."""
    return sorted(p.stem for p in (HERE / "data/year").glob("*.npz"))
