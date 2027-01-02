"""The detector of chapter 26 on Landsat 8: what each pass reads at the well, at places
where nothing leaks, and at leaks that were put in. It writes `fits/landsat.npz`."""

import json
import sys
from functools import cache

import numpy as np
from shelf import HERE, REPORTS
from scipy.ndimage import map_coordinates, uniform_filter

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


sys.path += [
    str(REPORTS / f"ftm-{n}") for n in ("persistency", "band-ratios", "full-light")
]

from air import GASES, opacity, slab, standard  # isort: skip
from fit_slab_or_layers import air_mass, kilograms  # isort: skip
from fit_sun_to_sensor import depths  # isort: skip
from gas import CONFIG as SHARED, UNIT  # isort: skip
from plant import CONFIG as PLANT, turned  # isort: skip
from radtrax.atmosphere import ATM_TO_PA
from radtrax.geo import landsat_srf
from radtrax.retrieval.band_table import BandTable
from watch import CONFIG as WATCH, places, reading_at, readings, shapes  # isort: skip


CONFIG = read_settings(__file__)
SIDE, PIXEL = 2 * WATCH["source"][0], SHARED["pixel"]


def table():
    """`gas.tables` of chapter 11 for Landsat's bands 6 and 7."""
    ax, air = SHARED["plumes"], standard(GASES["long"])
    plumes = np.concatenate([[0.0], np.geomspace(ax["least"], ax["most"], ax["count"])])
    paths = np.linspace(*SHARED["paths"])
    near = slab(air, float(air.p_pa[0] / ATM_TO_PA), float(air.t_k[0]))
    dark = {}
    for window, band in (("long", "B7"), ("short", "B6")):
        (lines, square), dry = depths(window)
        methane = opacity(window, ["CH4"])
        k = np.asarray(methane(near)).sum(0) / kilograms(near).sum()  # m2 kg-1
        share = np.asarray(
            landsat_srf(
                wavelengths_hr_nm=1e7 / np.asarray(methane.nu_cm)[::-1], bands=(band,)
            ).matrix
        )[0, ::-1]
        light = np.array(
            [
                [
                    np.exp(-a * (lines + square + dry + k * x * UNIT)) @ share
                    for x in plumes
                ]
                for a in paths
            ]
        )
        dark[band] = -np.log(light / light[:, :1])
    return dict(
        one=BandTable(paths, plumes, dark["B7"]),
        two=BandTable(paths, plumes, dark["B7"] - dark["B6"]),
    )


def passes():
    """ln(band 6 / band 7) of each day on the 20 m pixels of chapter 26, the well in the
    same one; and what is known about each."""
    with np.load(HERE / "data/landsat.npz") as f:
        light = f["bands"].astype(float)
    names = list(read_settings(HERE / "fetch_landsat.py")["bands"])
    days, logs = {}, {}
    half = read_settings(HERE / "fetch_landsat.py")["half"]
    at = half + (np.arange(SIDE) - WATCH["source"][0]) * PIXEL / CONFIG["pixel"]
    grid = np.stack(np.meshgrid(at, at, indexing="ij"))
    for one, d in zip(
        light, json.loads((HERE / "data/landsat.json").read_text()), strict=True
    ):
        ratio = np.log(one[names.index("B6")] / one[names.index("B7")])
        days[d["day"]] = d | dict(path=air_mass(d["sun"], 0.0))  # the later copy stays
        logs[d["day"]] = map_coordinates(ratio, grid, order=1)
    return np.array([logs[d] for d in days]), list(days.values())


@cache
def given():
    """What every pass needs, read once in each process."""
    logs, days = passes()
    clean = [d["day"] in CONFIG["clean"] for d in days]
    of = table()
    s = logs - np.median(logs[clean], 0)
    s -= np.median(s, (1, 2), keepdims=True)
    with np.load(REPORTS / "ftm-persistency/fits/torn.npz") as f:
        made = f["gas"]
    return s, days, of, places(), shapes(), made


def one_pass(i):
    """What the detector reads in pass `i`: the well, the empty places, and our leaks
    (the rate in t/h as if it blew with 3 m/s, and the reading)."""
    signals, days, of, at, forms, made = given()
    s, path = signals[i], days[i]["path"]
    faint = WATCH["plume"]["faint"]
    steep = float(of["two"](faint, path)) / faint
    best, way = readings(s, forms, steep)
    rng = np.random.default_rng([CONFIG["seed"], i])
    half = WATCH["plume"]["half"] + WATCH["reach"] + 1
    rows = []
    for _ in range(PLANT["each"]):
        row, column = at[rng.integers(len(at))]
        gas = turned(made[rng.integers(len(made))], rng.uniform(0, 2 * np.pi), 2 * half)
        cut = np.s_[row - half : row + half, column - half : column + half]
        for rate in PLANT["rates"]:
            extra = mean_signal(rate * gas, of, path)
            rows.append(
                [rate, reading_at(s[cut] + extra, forms, steep, (half, half))[0]]
            )
    row, column = WATCH["source"]
    return dict(
        day=days[i]["day"],
        well=float(best[row, column]),
        toward=int(way[row, column]),
        empty=best[tuple(at.T)].tolist(),
        planted=rows,
    )


def mean_signal(gas, of, path):
    """The signal of a leak in 30 m pixels, on the 20 m ones: each sees the mean light of
    three fine squares of 10 m."""
    fine = SHARED["leak"]["fine"]
    twelve = np.asarray(of["one"](gas, path))
    eleven = twelve - np.asarray(of["two"](gas, path))
    rows = np.arange(0, gas.shape[0], fine)
    wide = int(round(CONFIG["pixel"] / PIXEL * fine))
    at = np.ix_(rows + fine // 2, rows + fine // 2)
    both = [uniform_filter(np.exp(-v), wide)[at] for v in (eleven, twelve)]
    return np.log(both[0] / both[1])


if __name__ == "__main__":
    count = len(passes()[1])
    got = run_jobs(one_pass, [(i,) for i in range(count)])
    np.savez_compressed(
        HERE / "fits/landsat.npz",
        days=np.array([g["day"] for g in got]),
        well=np.array([g["well"] for g in got]),
        toward=np.array([g["toward"] for g in got]),
        empty=np.array([g["empty"] for g in got]),
        planted=np.array([g["planted"] for g in got]),
    )
