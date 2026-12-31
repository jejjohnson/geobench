"""How much the air above every place, and the air of a plume, take from the light at each wavenumber. Not a stage.

`python fetch_lines.py <folder>` reads HITRAN's lines (HAPI's `.data` and `.header`) from the folder, and writes `data/air.npz`.
"""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from radtrax.atmosphere import ATM_TO_PA, afgl_us_standard
from radtrax.spectroscopy.hitran import GasConfig, LUTGridConfig, compute_absorption_lut

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def layers():
    """The gases of the standard atmosphere in layers of equal weight: molecules/cm2, and their mean pressure (atm) and temperature (K)."""
    air = afgl_us_standard(gases=list(CONFIG["gases"])).with_vmr("CH4", CONFIG["ch4"]).with_vmr("CO2", CONFIG["co2"])
    pressure, warm, whole = np.asarray(air.p_pa) / ATM_TO_PA, np.asarray(air.t_k), np.asarray(air.air_column())
    order = np.argsort(pressure)
    above = np.empty_like(whole)
    above[order] = np.cumsum(whole[order]) - whole[order] / 2
    part = np.minimum((above / whole.sum() * CONFIG["layers"]).astype(int), CONFIG["layers"] - 1)
    out = {}
    for gas in CONFIG["gases"]:
        n = whole * np.asarray(air.vmr[gas])
        total = np.bincount(part, n)
        out[gas] = np.c_[total, np.bincount(part, n * pressure) / total, np.bincount(part, n * warm) / total]
    return out


def cross(folder, gas, window, pressure, temperature):
    """The cross-section of one gas in one window, cm2 a molecule."""
    low, high = CONFIG["windows"][window]
    lines = GasConfig(gas, CONFIG["gases"][gas], low, high + CONFIG["step"] / 2)
    grid = LUTGridConfig(T_grid=np.array([temperature]), P_grid=np.array([pressure]), nu_step=CONFIG["step"])
    return compute_absorption_lut(lines, grid, cache_dir=folder, progress=False)[1][:, 0, 0]


if __name__ == "__main__":
    folder, air, near = sys.argv[1], layers(), CONFIG["near"]
    for g, known in CONFIG["sha256"].items():
        if hashlib.sha256((Path(folder) / f"{g}.data").read_bytes()).hexdigest() != known:
            raise ValueError(f"{g}.data in {folder} holds other lines than those of this report")
    jobs = [(g, w, k) for g, w in product(air, CONFIG["windows"]) for k in range(CONFIG["layers"])] + [("CH4", w, -1) for w in CONFIG["windows"]]
    with ProcessPoolExecutor(4) as pool:
        runs = {j: pool.submit(cross, folder, j[0], j[1], *((air[j[0]][j[2], 1:]) if j[2] >= 0 else (near["pressure"], near["temperature"]))) for j in jobs}
        done = {j: r.result() for j, r in runs.items()}
    save = {}
    for w, (low, high) in CONFIG["windows"].items():
        for g in air:  # the depth of one passage straight down
            save[f"{w}_{g}"] = sum(done[g, w, k] * air[g][k, 0] for k in range(CONFIG["layers"])).astype("float32")
        save[f"{w}_plume"] = done["CH4", w, -1].astype("float32")
        print(w, {g: round(float(np.exp(-save[f"{w}_{g}"]).mean()), 3) for g in air}, save[f"{w}_plume"].max())
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/air.npz", **save, columns=np.array([air[g][:, 0].sum() for g in air]))
    print("columns, molecules/cm2", {g: f"{v[:, 0].sum():.3g}" for g, v in air.items()})
