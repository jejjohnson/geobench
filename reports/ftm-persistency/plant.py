"""Leaks of our own in the same pictures, to see which ones the detector of `watch.py`
misses."""

from functools import cache
from pathlib import Path

import numpy as np
from gas import CONFIG as SHARED, HOUR, UNIT, passes, plant, tables
from scipy.ndimage import map_coordinates
from watch import (
    CONFIG as WATCH,
    TONNE,
    ground,
    places,
    reading_at,
    shapes,
    signal,
    slope,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import eddy_plume_column


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def torn(number):
    """The gas of one leak of 1 t/h in a wind of its own (ppm m), as strong as if that
    wind blew with the speed that the detector assumes."""
    c = CONFIG
    rng = np.random.default_rng([c["seed"], number])
    w = c["worlds"]
    wind, depth = (np.exp(rng.uniform(*np.log(w[k]))) for k in ("wind", "depth"))
    gas = eddy_plume_column(
        rng,
        TONNE / HOUR,
        wind,
        depth,
        rng.uniform(*w["strength"]),
        c["cell"],
        c["cells"],
        c["at"],
        read_settings(HERE.parent / "ftm-mass-balance/make_plumes.py")["rule"],
    )
    return dict(
        number=number, gas=(gas / UNIT * wind / WATCH["plume"]["wind"]).tolist()
    )


def turned(gas, turn, side):
    """A plume on the fine points of a square of `side` pixels, its source in the middle
    one, blown `turn` radians anticlockwise from the right."""
    fine, wide = SHARED["leak"]["fine"], SHARED["pixel"]
    along = ((np.arange(side * fine) + 0.5) / fine - side // 2 - 0.5) * wide
    x, y = np.meshgrid(along, -along)
    a = x * np.cos(turn) + y * np.sin(turn)
    b = y * np.cos(turn) - x * np.sin(turn)
    at = np.array([b, a]) / CONFIG["cell"] + np.array(CONFIG["at"])[:, None, None]
    return map_coordinates(gas, at, order=1)


@cache
def given():
    """What every pass needs, read once in each process."""
    light, days = passes("desert")
    with np.load(HERE / "fits/torn.npz") as f:
        made = f["gas"]
    return light, days, ground(light, days), tables(), places(), shapes(), made


def one_pass(i):
    """What the detector reads at leaks of ours in pass `i`. One row a leak: the pass, the
    rate that was put in (t/h at the detector's wind), and the reading."""
    light, days, before, table, at, forms, made = given()
    d, of = days[i], table[days[i]["craft"]]
    s, steep = signal(light[i], before[d["craft"]]), slope(of, d["path"])
    rng = np.random.default_rng([CONFIG["seed"], CONFIG["torn"] + i])
    half = WATCH["plume"]["half"] + WATCH["reach"] + 1
    rows = []
    for _ in range(CONFIG["each"]):
        row, column = at[rng.integers(len(at))]
        gas = turned(made[rng.integers(len(made))], rng.uniform(0, 2 * np.pi), 2 * half)
        cut = np.s_[row - half : row + half, column - half : column + half]
        for rate in CONFIG["rates"]:
            new = plant(1.0, 1.0, rate * gas, of, d["path"])
            extra = np.log(new[0] / new[1])
            reading, _ = reading_at(s[cut] + extra, forms, steep, (half, half))
            rows.append([i, rate, reading])
    return dict(number=i, rows=rows)


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    made = run_jobs(torn, [(k,) for k in range(CONFIG["torn"])])
    np.savez_compressed(
        HERE / "fits/torn.npz", gas=np.array([m["gas"] for m in made], "float32")
    )
    _, days = passes("desert")
    rows = run_jobs(one_pass, [(i,) for i in range(len(days))])
    table = np.concatenate([r["rows"] for r in rows])
    np.save(HERE / "fits/planted.npy", table.astype("float32"))
