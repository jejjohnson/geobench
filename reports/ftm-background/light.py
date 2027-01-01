"""The light of a scene: what the air of chapter 9 leaves in each band of the camera, for more or less water, and what a plume of methane takes on top."""

import json
from functools import cache
from pathlib import Path

import jax
import numpy as np
from air import GASES, HERE as FULL, Bands, kilograms, merged, opacity, standard
from continuum import continuum
from fit_slab_or_layers import air_mass, ppm_m
from scipy.interpolate import RegularGridInterpolator

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
WATER = np.array(CONFIG["water"])  # times the standard atmosphere's
PLUME = np.array(CONFIG["plume"])  # ppm m


@cache
def depths(window, between=1.0):
    """Vertical optical depths on the window's wavenumbers: of water by the first and the second power of its amount, of the other gases, and of 1 ppm m of methane at the ground. `between` scales what water takes between its lines."""
    air = merged(standard(GASES[window]), CONFIG["layers"])
    nu = np.asarray(opacity(window).nu_cm)
    lines = np.asarray(opacity(window, ["H2O"])(air)).sum(0)
    dry = np.asarray(opacity(window)(air)).sum(0) - lines
    one = between * np.asarray(continuum(nu, air)).sum(0)
    two = between * np.asarray(continuum(nu, air.with_vmr("H2O", 2 * air.vmr["H2O"]))).sum(0)
    square = (two - 2 * one) / 2  # water beside water
    methane = standard(["CH4"])
    k = np.asarray(opacity(window, ["CH4"])(methane))[0] / kilograms(methane)[0]
    return nu, (lines + one - square, square), dry, k * ppm_m(standard())


class Light:
    """What the bands of a scene see: the Sun, and the share that the air leaves of it."""

    def __init__(self, nm, slant, path, sun, table):
        self.nm, self.slant, self.path = nm, float(slant), float(path)
        self.sun, self.table = sun, table  # W m-2 nm-1, and ln of a share
        self.known = np.isfinite(sun)
        self._read = RegularGridInterpolator((WATER, PLUME), table)

    @classmethod
    def compute(cls, nm, fwhm, sun, view, between=1.0):
        """From the lines of the gases, for the angles of the Sun and the camera."""
        nm, path = np.asarray(nm), air_mass(sun, view)
        lamp = np.load(FULL / "data/sun.npz")
        above = np.full(len(nm), np.nan)
        table = np.full((len(WATER), len(PLUME), len(nm)), np.nan)
        for window in GASES:
            nu, (wet, wetter), dry, plume = depths(window, between)
            here = (nm - 2.5 * fwhm > 1e7 / nu[-1]) & (nm + 2.5 * fwhm < 1e7 / nu[0])
            bands = Bands(nu, [dict(centre=c, width=w) for c, w in zip(nm[here], np.asarray(fwhm)[here], strict=True)])
            sun_nu = np.interp(1e7 / nu, lamp["nm"], lamp["w"])
            above[here] = bands(sun_nu)
            for i, m in enumerate(WATER):
                for j, x in enumerate(PLUME):
                    tau = dry + m * wet + m**2 * wetter + x * plume
                    table[i, j, here] = bands(sun_nu * np.exp(-path * tau)) / above[here]
        return cls(nm, np.cos(np.deg2rad(sun)), path, above, np.log(table))

    @classmethod
    def load(cls, scene):
        """As `fit_light.py` wrote it."""
        with np.load(HERE / f"fits/light_{scene}.npz") as f:
            return cls(**f)

    def through(self, water=1.0, plume=0.0):
        """ln of the share that the air and a plume leave, (..., bands); nan where no lines were computed."""
        at = np.stack(np.broadcast_arrays(np.asarray(water, float), np.asarray(plume, float)), -1)
        return self._read(at.reshape(-1, 2)).reshape(*at.shape[:-1], -1)

    def shadow(self, plume, water=1.0):
        """ln of what a plume leaves of the light, on top of the air: 0 in the bands where methane does nothing or isn't known."""
        plume = np.asarray(plume, float)
        clean = self.through(water, 0.0)
        faint = (self.through(water, PLUME[1]) - clean) / PLUME[1]
        # less gas than none is the straight line of a faint plume, carried on
        less = np.minimum(plume, 0.0)[..., None] * faint
        return np.nan_to_num(self.through(water, np.maximum(plume, 0.0)) - clean + less)

    def target(self, water=1.0, step=100.0):
        """The slope of ln light for a faint plume, per ppm m."""
        return self.shadow(step, water) / step


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(values, indent=1, allow_nan=False))
