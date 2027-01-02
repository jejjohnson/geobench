"""The chain of tutorial 1.1, a function for each link: the plume, the light that it takes,
the picture, and the way back to kilograms an hour."""

import json
import sys
from functools import cache
from pathlib import Path

import jax
import numpy as np
import xarray as xr
from plumax.gauss_plume import simulate_plume
from plumax.obs import ppm_m_to_column_mass
from radtrax.atmosphere import ViewingGeometry
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import build_nb_lut, lookup_nb
from scipy.ndimage import gaussian_filter

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
# chapter 8: methane in one slab, and chapter 19: masks
sys.path += [str(REPORTS / f"ftm-{name}") for name in ("beer-lambert", "mass-balance")]

from balance import CONFIG as BALANCE, distance, draw_mask
from gas import METHANE, PRESENT


CONFIG = read_settings(__file__)
STATION, GRID, AIR = (CONFIG[k] for k in ("station", "grid", "air"))
SIZE, CELLS, SOURCE = GRID["size"], tuple(GRID["cells"]), tuple(GRID["source"])
HOUR = 3600.0
PPM_M = float(  # kg/m2 in one ppm m
    ppm_m_to_column_mass(
        1.0, pressure_pa=AIR["pressure"], temperature_k=AIR["temperature"]
    )
)


# ---- the valve and the wind
def plume(rate=STATION["rate"], wind=STATION["wind"]):
    """The extra methane above each pixel of the picture, kg/m2: plumax's steady plume,
    added up over the heights and averaged over the pixels. The wind blows along the rows."""
    fine, step = GRID["fine"], SIZE / GRID["fine"]
    (rows, columns), (row, column) = CELLS, SOURCE
    edge = lambda count, at: (  # the middles of the fine cells, m from the leak
        (0.5 - (at + 0.5) * fine) * step,
        ((count - at - 0.5) * fine - 0.5) * step,
        count * fine,
    )
    made = simulate_plume(
        rate / HOUR,
        (0.0, 0.0, STATION["height"]),
        wind,
        270.0,
        STATION["letter"],
        edge(columns, column),
        edge(rows, row),
        (0.0, GRID["top"], GRID["layers"]),
    )
    gas = made.column_concentration.transpose("y", "x").to_numpy()
    return gas.reshape(rows, fine, columns, fine).mean((1, 3))


# ---- the light
class Light:
    """What a plume takes from the light of the two bands, in one slab of air."""

    def __init__(self):
        with np.load(HERE / "fits/ground.npz") as f:
            self.ground = np.stack([f["methane"], f["beside"]]).astype(float)
            self.clean, self.noise = f["clean"], f["noise"]
            bands = {"methane": (f["nm"], f["width"]), "beside": (f["near"], f["wide"])}
            self.path = float(ViewingGeometry.from_angles(*f["angles"]).air_mass())
        table = CONFIG["table"]
        self.left = []
        with xr.open_dataset(REPORTS / "ftm-full-light/data/long_CH4.nc") as lines:
            for name, (nm, width) in bands.items():
                more = table["widths"] * width
                fine = np.linspace(nm[0] - more[0], nm[-1] + more[-1], table["points"])
                made = build_nb_lut(
                    lines,
                    SpectralResponseFunction(
                        fine, nm, width, tuple(f"{name} {v:.0f}" for v in nm)
                    ),
                    T_K=table["temperature"],
                    p_atm=table["pressure"],
                    amf=self.path,
                    max_delta_column=table["most"],
                    n_grid=table["count"],
                    background_column=PRESENT / METHANE,
                )
                self.left.append(made)
        few = np.array([table["few"]])
        # the share of the light that a kg/m2 takes from one band more than from the other
        slope = np.diff(-np.log(self.kept(few * METHANE)[:, 0]))[0] / (few[0] * METHANE)
        self.slope = float(-slope)

    def kept(self, gas):
        """The share of the light that each band keeps under some gas, kg/m2."""
        return np.stack(
            [lookup_nb(np.maximum(gas, 0) / METHANE, t).mean(0) for t in self.left]
        )

    def read(self, lights):
        """The gas in two pictures, by a straight line, kg/m2. Its zero is that of the
        whole scene, column by column of the detector."""
        return -np.log(lights[0] / lights[1]) / self.slope


class Ground:
    """Pieces of the real desert: what the two bands read where there is no gas."""

    def __init__(self, light):
        reading = light.read(light.ground)
        self.divided = float(reading[light.clean].std())  # by the ratio alone
        some = np.where(light.clean, reading, np.nan)
        reading = reading - np.nanmedian(some, axis=0)
        self.clean, self.full = light.clean, light.ground
        # where a real plume was, clean pixels of the same detector column stand in
        rng = np.random.default_rng(CONFIG["seed"])
        for column, good in zip(reading.T, self.clean.T, strict=True):
            column[~good] = rng.choice(column[good], (~good).sum())
        self.reading = reading
        self.noise = float(reading[self.clean].std())
        blur = BALANCE["blur"]
        soft = gaussian_filter(reading, blur)
        self.soft = {blur: float(soft[self.clean].std())}  # as `draw_mask` asks for it

    def piece(self, rng):
        """A place for a picture with hardly any real plume in it, as two slices."""
        while True:
            at = [
                int(rng.integers(0, n - m + 1))
                for n, m in zip(self.clean.shape, CELLS, strict=True)
            ]
            box = tuple(slice(a, a + m) for a, m in zip(at, CELLS, strict=True))
            if self.clean[box].mean() > CONFIG["mostly_clean"]:
                return box


# ---- the way back
def outline(reading, ground, line=None):
    """The plume in a picture of gas, by the mask of chapter 19."""
    return draw_mask(reading, ground, line, near=SOURCE)


WAY = distance(CELLS, SOURCE, SIZE)[0]


def weigh(reading, mask):
    """The kg in a mask, and how far it reaches from the leak   [m]."""
    if not mask.any():
        return 0.0, np.nan
    return float(reading[mask].sum() * SIZE**2), float(WAY[mask].max() + SIZE / 2)


def leak(mass, length, wind):
    """Q = M U / L   [kg/h]."""
    return HOUR * mass * wind / length


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")
