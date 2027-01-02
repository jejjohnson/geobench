"""The 68 releases of Project Prairie Grass, read the same way by every page."""

import json
from pathlib import Path

import numpy as np
from geophysix.surface_layer import heat_correction, momentum_correction
from plumax.gauss_plume import BRIGGS_DISPERSION_PARAMS
from plumax.gauss_plume.dispersion import calculate_briggs_dispersion

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
PRINTED = read_settings(HERE / "fetch_grass.py")
ARCS = np.array(PRINTED["arcs"], float)
HEIGHTS = np.array(PRINTED["tower_heights"])
LEVELS = np.array(PRINTED["mast_heights"])


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")


def across(gas, arc):
    """One arc of samplers: metres along it, and the gas with lost readings filled in
    from their neighbours."""
    step = np.radians(CONFIG["steps"][arc])
    gas = gas[: round(np.pi / step) + 1]
    at = np.arange(len(gas))
    lost = np.isnan(gas)
    return at * step * ARCS[arc], np.interp(at, at[~lost], gas[~lost])


def profile(towers):
    """The gas at each height, added up over the towers, with lost readings filled in from
    above and below. None if a tower with gas in it has lost one of its ends, or if the
    towers lost too many readings."""
    rule = CONFIG["towers"]
    if np.isfinite(towers).sum() < rule["fewest"]:
        return None
    total, much = np.zeros(len(HEIGHTS)), rule["faint"] * np.nanmax(towers)
    for tower in towers:
        seen = np.isfinite(tower)
        if not seen.any():
            return None
        ends = HEIGHTS[seen][[0, -1]]
        cut = ends[0] > CONFIG["sampler"], ends[1] < HEIGHTS[-1]
        if any(c and v > much for c, v in zip(cut, tower[seen][[0, -1]], strict=True)):
            return None
        total += np.interp(HEIGHTS, HEIGHTS[seen], tower[seen])
    return total


def bell(along, gas):
    """The gas under a curve, and its middle and its width, from sums."""
    total = gas.sum() * (along[1] - along[0])
    middle = (gas @ along) / gas.sum()
    return total, middle, np.sqrt((gas @ (along - middle) ** 2) / gas.sum())


def air(wind, temperature, roughness):
    """The friction velocity and the inverse Obukhov length that fit a mast's wind and
    temperature best, by Monin and Obukhov's law with one roughness."""
    rule = CONFIG["mast"]
    use = (LEVELS >= rule["from"]) & (LEVELS <= rule["to"])
    windy, warm = use & np.isfinite(wind), use & np.isfinite(temperature)
    theta = temperature + rule["lapse"] * LEVELS
    kelvin = np.nanmean(temperature[use]) + 273.15
    inverse = np.linspace(*rule["inverse"])[:, None]
    up = np.log(LEVELS / roughness) - momentum_correction(LEVELS * inverse)
    hot = np.log(LEVELS) - heat_correction(LEVELS * inverse)
    # the wind's slope through the origin, and the slope of the temperature
    star = (up[:, windy] @ wind[windy]) / (up[:, windy] ** 2).sum(1)
    lean = hot[:, warm] - hot[:, warm].mean(1, keepdims=True)
    scale = (lean @ theta[warm]) / (lean**2).sum(1)
    # 1/L = κ g θ* / (θ u*²), with both scales divided by κ
    off = rule["gravity"] * scale / (kelvin * star**2) - inverse[:, 0]
    best = np.argmin(np.abs(off))
    return rule["kappa"] * star[best], float(inverse[best, 0])


def releases():
    """Every release: its rate, its wind, its air, and what each arc says of the plume."""
    with np.load(HERE / "data/grass.npz") as file:
        d = dict(file)
    hour = np.array([int(w[11:13]) for w in d["when"]])
    # the samplers lost some of their water: the factors that the report prints for it
    kept = np.where(np.isfinite(d["kept"]), d["kept"], 1.0)
    vane = d["vane"][:, 0, 0]
    d["day"] = (hour >= CONFIG["day"][0]) & (hour < CONFIG["day"][1])
    d["speed"] = np.where(
        np.isfinite(vane), vane, d["wind"][:, LEVELS == CONFIG["low"]][:, 0]
    )
    plumes = [
        [across(g, a) for a, g in enumerate(gas * k[:, None])]
        for gas, k in zip(d["gas"], kept, strict=True)
    ]
    d["plumes"] = plumes
    d["towers"] = d["towers"] * kept[:, 1][:, None, None]
    bells = np.array([[bell(*p) for p in row] for row in plumes])
    d["under"], d["middle"], d["wide"] = np.moveaxis(bells, -1, 0)
    d["peak"] = np.array([[p[1].max() for p in row] for row in plumes])
    edge = np.array([[max(p[1][0], p[1][-1]) for p in row] for row in plumes])
    # a plume that leaves the half circle is cut off
    d["whole"] = (edge <= CONFIG["edge"] * d["peak"]).all(1)
    return d


def wind_at(wind):
    """A function that gives a mast's wind at any height: between its levels straight in
    the logarithms."""
    good = np.isfinite(wind)
    high, speed = np.log(LEVELS[good]), np.log(wind[good])
    return lambda z: np.exp(np.interp(np.log(z), high, speed))


def widths(letter, x):
    """Briggs' σ_y and σ_z   [m] at the distances x."""
    wide, tall = calculate_briggs_dispersion(x, BRIGGS_DISPERSION_PARAMS[letter])
    return np.asarray(wide, float), np.asarray(tall, float)


def quantiles(values, at=(0.1, 0.5, 0.9)):
    return np.quantile(values, at).tolist()
