"""The detector of `watch.py` over a gas field: what it reads at 925 well pads and at as
many empty places on every clear day of a year, for plumes and for plumes turned into
light (`fits/field.npz`); and the same at pads with a leak of ours (`fits/field_planted.npz`)."""

import csv
import itertools
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
from fit_slab_or_layers import air_mass
from gas import number, plant as put_in, tables
from plant import HERE, turned
from pyproj import Transformer
from scipy import fft
from scipy.ndimage import maximum_filter
from watch import CONFIG as WATCH, is_plume, reading_at, shapes

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELD = read_settings(HERE / "field.py")
FETCH = read_settings(HERE / "fetch_field.py")


def pads():
    """The places that chapter 23 lists as well pads: row, column and name."""
    with (HERE.parent / "ftm-site-map/sites.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    to_map = Transformer.from_crs("EPSG:4326", FETCH["epsg"], always_xy=True)
    east, north = to_map.transform(
        *(np.array([float(r[k]) for r in rows]) for k in ("longitude", "latitude"))
    )
    west, top = FETCH["corner"]
    at = np.stack([top - north, east - west], 1) / FETCH["pixel"]
    return at.astype(int), np.array([r["id"] for r in rows])


def empties(at, count):
    """Places drawn at random, all far from a pad."""
    rng, out = np.random.default_rng(FIELD["seed"]), []
    low, high = FIELD["edge"], np.array(FETCH["size"]) - FIELD["edge"]
    while len(out) < count:
        place = rng.integers(low, high)
        if np.hypot(*(at - place).T).min() > FIELD["away"]:
            out.append(place)
    return np.array(out)


def log_ratios():
    """The log ratio of every picture, their names, and for each the pictures around it in
    time: the middle of those is the ground without gas."""
    with np.load(HERE / "data/field.npz") as f:
        logs, names = f["ratios"] * np.float32(FETCH["step"]), f["names"]
    when = np.array([number(n.split("_")[2]) for n in names])
    order = np.argsort(np.abs(when - when[:, None]), axis=1, kind="stable")
    return logs, names, order[:, 1 : FIELD["around"] + 1]


def read_all(logs, around, at, forms):
    """What the detector reads at every place, (2, days, places): for gas, and for its
    mirror image, a plume that is brighter and not darker. And the directions of the first, and the
    middle change of each picture."""
    rows, columns = FETCH["size"]
    wide, half = 2 * WATCH["reach"] + 1, WATCH["plume"]["half"]
    size = [fft.next_fast_len(n + 2 * half, real=True) for n in (rows, columns)]
    middles = np.zeros(len(logs))
    turned_round = [fft.rfft2(f[::-1, ::-1].astype("float32"), size) for f in forms]

    def day(i):
        s = logs[i] - np.median(logs[around[i]], 0)
        middles[i] = np.median(s)
        whole, plus, minus = fft.rfft2(s - middles[i], size), [], []
        for form in turned_round:
            of = fft.irfft2(whole * form, size)
            of = of[half - 1 : half - 1 + rows, half - 1 : half - 1 + columns]
            plus.append(maximum_filter(of, wide)[tuple(at.T)])
            minus.append(maximum_filter(-of, wide)[tuple(at.T)])
        plus = np.array(plus)
        return plus.max(0), np.array(minus).max(0), plus.argmax(0)

    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        plus, minus, toward = zip(*pool.map(day, range(len(logs))), strict=True)
    return np.array([plus, minus]), np.array(toward), middles


def looks(read, pad):
    """What a typical empty place reads on each day, and which days are looks."""
    noise = np.median(read[0][:, ~pad], 1)
    return noise, noise <= FIELD["usable"] * np.median(noise)


@cache
def given():
    """What every case needs, read once in each process."""
    with np.load(HERE / "data/field.npz") as f:
        paths = [air_mass(90 - sun, CONFIG["view"]) for sun in f["suns"]]
    with np.load(HERE / "fits/torn.npz") as f:
        torn = f["gas"]
    return tables(), paths, torn, shapes()


def one_case(case, cut, crafts, around, middles, share, rate, winds):
    """A leak of ours at one pad, on for a share of the days: the readings of every day for
    both signs, the directions, and which days it was on. `cut` is the log ratio around
    the pad, (days, rows, columns). The gas is in it before we take the ground away, so a
    leak that is often on hides in its own ground, as a real one does."""
    table, paths, torn, forms = given()
    rng = np.random.default_rng([CONFIG["planted"]["seed"], case + 1])
    days, side = len(cut), cut.shape[-1]
    on, new = rng.random(days) < share, cut.copy()
    for i in np.flatnonzero(on):
        gas = rate * turned(
            torn[rng.integers(len(torn))],
            rng.choice(winds) + rng.normal(0, CONFIG["planted"]["shake"]),
            side,
        )
        eleven, twelve = put_in(1.0, 1.0, gas, table[crafts[i]], paths[i])
        new[i] += np.log(eleven / twelve)
    read = []
    for i in range(days):
        s = new[i] - np.median(new[around[i]], 0) - middles[i]
        read.append([reading_at(a * s, forms, 1.0, (side // 2,) * 2) for a in (1, -1)])
    read = np.array(read)
    return dict(
        number=case,
        read=read[..., 0].T.tolist(),
        toward=read[:, 0, 1].tolist(),
        on=on.tolist(),
    )


if __name__ == "__main__":
    listed, ids = pads()
    edge, size = FIELD["edge"], np.array(FETCH["size"])
    inside = ((listed >= edge) & (listed < size - edge)).all(1)
    at = np.concatenate([listed[inside], empties(listed, inside.sum())])
    forms, (logs, names, around) = shapes(), log_ratios()
    read, toward, middles = read_all(logs, around, at, forms)
    np.savez_compressed(
        HERE / "fits/field.npz",
        names=names,
        at=at,
        pad=np.arange(len(at)) < inside.sum(),
        ids=ids[inside],
        read=read.astype("float32"),
        toward=toward.astype("int8"),
    )
    # the winds of our leaks: the directions in which the real plumes at the well went
    with np.load(HERE / "fits/well.npz") as f:
        hit = f["leaking"] & f["usable"] & is_plume(f["well"], f["noise"])
        winds = 2 * np.pi * f["toward"][hit] / WATCH["plume"]["directions"]
    c = CONFIG["planted"]
    kinds = list(itertools.product(c["shares"], c["rates"]))
    kind = np.array([kinds[k % len(kinds)] for k in range(c["cases"])])
    which = np.random.default_rng(c["seed"]).choice(
        inside.sum(), c["cases"], replace=False
    )
    half = WATCH["plume"]["half"] + WATCH["reach"] + 1
    crafts = [CONFIG["crafts"][n[:3]] for n in names]
    jobs = []
    for j, (row, column) in enumerate(at[which]):
        cut = logs[:, row - half : row + half, column - half : column + half]
        jobs.append((j, cut, crafts, around, middles, *kind[j], winds))
    made = run_jobs(one_case, jobs)
    np.savez_compressed(
        HERE / "fits/field_planted.npz",
        read=np.array([m["read"] for m in made], "float32"),
        toward=np.array([m["toward"] for m in made], "int8"),
        on=np.array([m["on"] for m in made]),
        share=kind[:, 0],
        rate=kind[:, 1],
        pad=which,
    )
