"""The bands of 10.1: the light that comes back through the air and a plume, and what each satellite makes of it."""

from pathlib import Path

import jax
import numpy as np
from radtrax.atmosphere import AVOGADRO_PER_MOL, CM2_PER_M2, ViewingGeometry
from radtrax.geo import landsat_srf, sentinel2_srf
from radtrax.instrument import SpectralResponseFunction
from satellites import COLUMN
from satellites import CONFIG as SKY

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
LINES = read_settings(HERE / "fetch_lines.py")
AIR = np.load(HERE / "data/air.npz")
MOLECULES = SKY["background"] * AVOGADRO_PER_MOL / CM2_PER_M2  # of methane above every place, a cm2
PATH = float(ViewingGeometry.from_angles(CONFIG["sun"], 0.0).air_mass())  # down with the sun and up to the satellite


def window(name):
    """The wavelengths of a window, nm, growing."""
    low = LINES["windows"][name][0]
    return 1e7 / (low + LINES["step"] * np.arange(len(AIR[f"{name}_CH4"])))[::-1]


def light(name, plume=0.0, gases=("CH4", "H2O", "CO2")):
    """The share of the light that comes back, at each wavelength of the window. `plume` in columns of the background."""
    depth = sum(AIR[f"{name}_{g}"].astype(float) for g in gases) + plume * MOLECULES * AIR[f"{name}_plume"].astype(float)
    return np.exp(-PATH * depth)[::-1]


def plume_depth(name):
    """What one more column of the background, as a plume, takes: the exponent, at each wavelength."""
    return (PATH * MOLECULES * AIR[f"{name}_plume"].astype(float))[::-1]


def gaussian(name, middle, fwhm):
    """The response matrix of Gaussian channels, a row each that adds up to one."""
    middle = np.atleast_1d(middle).astype(float)
    return np.asarray(SpectralResponseFunction(wavelengths_hr_nm=window(name), band_centers_nm=middle, band_widths_nm=np.full(len(middle), fwhm), band_names=tuple(f"{m:g}" for m in middle), srf_type="gaussian").matrix)


def instruments():
    """Each satellite's bands: its window, the names, and the response matrix."""
    out = {}
    for name, srf in {"Sentinel-2": (sentinel2_srf, ("B11", "B12")), "Landsat 8": (landsat_srf, ("B6", "B7"))}.items():
        for band, w in zip(srf[1], ("short", "long"), strict=True):
            out[f"{name} {band}"] = (w, np.asarray(srf[0](wavelengths_hr_nm=window(w), bands=(band,)).matrix)[0])
    for name, channel in CONFIG["narrow"].items():
        w = "long" if channel["where"][0] > 2000 else "short"
        low, high = channel["where"]
        middles = np.arange(low, high, min(channel["fwhm"] * CONFIG["apart"][0], CONFIG["apart"][1]))
        clean, more, best = light(w), light(w, CONFIG["try"]), (0.0, 0.0)
        for part in np.array_split(middles, len(middles) // 60 + 1):  # a few at a time, or the matrix is too large
            m = gaussian(w, part, channel["fwhm"])
            y = m @ clean
            strong = (y - m @ more) / np.sqrt(y)  # the light that a small plume takes, over the noise of the light
            best = max(best, (float(strong.max()), float(part[strong.argmax()])))
        out[name] = (w, gaussian(w, best[1], channel["fwhm"])[0])
        print(f"{name}: the best channel is at {best[1]:.2f} nm")
    return out
