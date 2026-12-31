"""Checks of the numbers of chapter 8 against other ways to them. Run by hand; it stops at the first that fails."""

import json
import time

import numpy as np
from gas import CONFIG, HERE, METHANE, PPM_M, PRESENT, SLAB, Band, absorption, slant_axis, table
from radtrax.instrument.srf import SpectralResponseFunction
from radtrax.slab import forward_nonlinear

from geobench.tutorials.settings import read_settings


slab, bend, path = (
    json.loads((HERE / f"fits/{n}.json").read_text()) for n in ("slab", "bend", "path")
)
CONFIG_PATH = read_settings(HERE / "fit_path.py")
kept = table()
nu, k = absorption(kept)
wide = Band(nu, k, CONFIG["band"])


def close(what, ours, other, within):
    gap = float(np.max(np.abs(np.asarray(ours) / np.asarray(other) - 1)))
    print(f"{what}: {gap:.1e} apart")
    assert gap < within, what


# 1. The weights. 11 g of methane: the share of the molecules times the weight of the air, by hand.
close("the column", PRESENT, 1.9e-6 * 101325 / 9.80665 * 16.0425 / 28.9647, 2e-5)
close("1 ppm m", PPM_M, 1e-6 * 101325 / (8.314462618 * 288) * METHANE, 1e-6)

# 2. The band on a grid of wavenumbers that is twice as coarse, and by radtrax's own slab.
coarse = Band(nu[::2], k[::2], CONFIG["band"])
S = PRESENT * np.array([0.1, 1, 10])
close("a coarser grid", wide.light(S), coarse.light(S), 1e-3)
wavelength = np.linspace(2290, 2345, 20001)
sensor = SpectralResponseFunction(
    wavelength, np.array([CONFIG["band"]["centre"]]), np.array([CONFIG["band"]["width"]]), ("b",)
)
light = forward_nonlinear(
    kept, 1e7 / wavelength[::-1], T_K=SLAB["temperature"], p_atm=SLAB["pressure"],
    vmr=CONFIG["vmr"], path_length_cm=slab["path_km"] * 1e5, amf=bend["air_mass"],
).transmittance[::-1]
close("radtrax's slab in the band", bend["before"], sensor.apply(light[None])[0, 0], 1e-3)

# 3. The table of the band: between its entries against the integral.
axis = slant_axis()
many = np.random.default_rng(0).uniform(0, 1.5, 400)
close("the table", np.interp(many, axis, slab["curve"]), wide.light(many), 1e-4)

# How much faster the table is than the integral over the colours. A clock, so no two runs agree.
start = time.perf_counter()
wide.light(many)
slow = time.perf_counter() - start
start = time.perf_counter()
np.interp(np.tile(many, 1000), axis, slab["curve"])
print(f"the table is {slow / (time.perf_counter() - start) * 1000:,.0f} times faster")

# 4. The slope at today's air by a small step, and the line's error by the next term of the series.
A = bend["air_mass"]
step = 1e-6
slope = (wide.light(A * PRESENT) - wide.light(A * (PRESENT + step))) / step / wide.light(A * PRESENT)
close("the mean absorption", bend["k"], slope / A, 1e-4)
close("the rule for 5 %", bend["second"]["band"], bend["limits"]["band"]["taylor"], 0.06)

# 5. The plume: what crosses the wind each second is what leaks, once the plume is 1 km long.
truth = np.load(HERE / "fits/bend.npz")["truth"]  # kg m-2 for 1 kg h-1
close("the leak", truth[:, 40:].sum(0).mean() * 30 * 3 * 3600, 1.0, 0.02)

# 6. The Sun at the two solstices, from the declination of 23.44 degrees and an hour angle of 22.5.
phi = np.deg2rad(CONFIG_PATH["place"]["latitude"])
for day, tilt in ((171, 23.44), (354, -23.44)):
    d, h = np.deg2rad(tilt), np.deg2rad(15 * (12 - CONFIG_PATH["hour"]))
    sun = np.rad2deg(np.arccos(np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(h)))
    close(f"the Sun on day {day}", path["year"]["here"][day], sun, 0.02)
