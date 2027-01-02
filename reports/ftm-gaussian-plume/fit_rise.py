"""The numbers of tutorial 3.3: how high hot or light gas rises, where the laws for it come
from, and what that does to a nose, a picture and a wind."""

import sys

import numpy as np
from grass import HERE, save, widths
from plumax.gauss_plume import (
    STABILITY_CLASSES,
    BriggsPlumeRise,
    golder_stability_class,
)

from geobench.tutorials.settings import read_settings


sys.path.append(
    str(HERE.parent / "ftm-near-ground")
)  # the year of weather of chapter 2

from weather import model, scales


CONFIG = read_settings(__file__)
AIR = CONFIG["air"]
LETTERS = "".join(STABILITY_CLASSES)


def volume(rate, mole, temperature):
    """The volume [m3/s] of a gas that leaves at `rate` [kg/s]."""
    return rate * AIR["gas_constant"] * temperature / (mole * AIR["pressure"])


def push_of_light_gas(rate, mole, temperature):
    """F = g V (1 - ρ/ρ_air) / π   [m4/s3] of a gas that is light or warm."""
    density = (mole / AIR["mole"]) * (AIR["temperature"] / temperature)
    flow = volume(rate, mole, temperature)
    return AIR["gravity"] * flow * (1 - density) / np.pi


def push_of_heat(power):
    """F = g P / (π c ρ T)   [m4/s3] of a power [W] that warms the air."""
    density = AIR["pressure"] * AIR["mole"] / AIR["gas_constant"]  # ρ T   [kg K/m3]
    return AIR["gravity"] * power / (np.pi * AIR["heat"] * density)


def push_of_flare(burnt):
    """F of a flare that burns so much gas [kg/h]: what isn't shone away warms the air."""
    rule = CONFIG["flare"]
    return push_of_heat(burnt / 3600 * rule["energy"] * (1 - rule["shone"]))


def briggs(push, letter):
    """plumax's rise for a given F. It wants a stack, so we hand it a wide, slow one: then
    the speed of the gas itself lifts nothing."""
    warm, wide = CONFIG["stack"]["temperature"], CONFIG["stack"]["diameter"]
    cold = AIR["temperature"]
    speed = push * 4 * warm / (AIR["gravity"] * wide**2 * (warm - cold))
    return BriggsPlumeRise(
        exit_velocity=speed,
        exit_temperature=warm,
        stack_diameter=wide,
        ambient_temperature=cold,
        stability_class=letter,
    )


def followed(push, wind, x, stability=0.0):
    """The height of a slice of the plume that drifts with the wind and takes in air, so
    that its radius is β times its height:

        d(w r²)/dt = F/U,   dF/dt = −s U w r²,   dz/dt = w,   t = x/U

    With s = 0 this is z³ = 3 F t² / (2 β² U), which is Briggs' 1.6 F^(1/3) x^(2/3) / U.
    """
    late = np.asarray(x) / wind
    beta = CONFIG["entrainment"]
    if stability == 0:
        return (3 * push * late**2 / (2 * beta**2 * wind)) ** (1 / 3)
    swing = np.sqrt(stability) * late
    return (3 * push * (1 - np.cos(swing)) / (beta**2 * wind * stability)) ** (1 / 3)


def gases():
    """What lifts the same 1,000 kg/h of methane, or a flare that fails to burn it."""
    rule, rate = CONFIG["gases"], CONFIG["rate"] / 3600
    cold = AIR["temperature"]
    rows = dict(
        leak=push_of_light_gas(rate, AIR["methane"], cold),
        exhaust=push_of_heat(rule["exhaust"]["megawatts"] * 1e6),
        flare=push_of_flare(rule["flare"]["burnt"]),
    )
    far, wind = CONFIG["far"], CONFIG["wind"]
    out = {}
    for name, push in rows.items():
        rise = {m: float(briggs(push, m)(far, wind_speed=wind)) for m in ("D", "F")}
        out[name] = dict(push=float(push), rise=rise)
    return out


def curves():
    """Rise against distance for several flares, by Briggs' law and by following a slice."""
    x = np.geomspace(*CONFIG["curve"])
    wind = CONFIG["wind"]
    out = dict(x=x, neutral={}, stable={})
    for burnt in CONFIG["burns"]:
        push = push_of_flare(burnt)
        still = briggs(push, "F")
        s = float(still.stability_parameter())
        out["neutral"][str(burnt)] = dict(
            law=np.asarray(briggs(push, "D")(x, wind_speed=wind)),
            slice=followed(push, wind, x),
        )
        out["stable"][str(burnt)] = dict(
            law=np.asarray(still(x, wind_speed=wind)), slice=followed(push, wind, x, s)
        )
    return out


def smells():
    """The methane at a nose downwind: a flare that lets 1,000 kg/h through, lit and with
    its flame gone, in each air."""
    x, wind = np.geomspace(*CONFIG["curve"]), CONFIG["wind"]
    low = CONFIG["flare"]["height"]
    lit = push_of_flare(CONFIG["gases"]["flare"]["burnt"])
    unlit = push_of_light_gas(CONFIG["rate"] / 3600, AIR["methane"], AIR["temperature"])
    out = dict(x=x)
    for m in CONFIG["letters"]:
        curve = widths(m, x)
        rows = {}
        for name, push in dict(lit=lit, unlit=unlit).items():
            rise = np.asarray(briggs(push, m)(x, wind_speed=wind))
            high = low + rise
            # the climb itself opens the plume too (plumax's formula has no such term)
            wide, tall = (np.hypot(v, rise / CONFIG["spread"]) for v in curve)
            z = CONFIG["nose"]
            up = sum(np.exp(-0.5 * ((z + k * high) / tall) ** 2) for k in (-1, 1))
            gas = CONFIG["rate"] / 3600 * up / (2 * np.pi * wind * wide * tall)
            rows[name] = gas / AIR["density"] * 1e6  # ppm
        out[m] = rows
    return out


def year():
    """Every hour of a year at one place: how high a flare's gas ends, how fast the wind is
    there, and whether that is above the lid."""
    rule = CONFIG["year"]
    air = model("era5", rule["place"])
    ten = np.hypot(air["u10"], air["v10"])
    hundred = np.hypot(air["u100"], air["v100"])
    calm = ten < rule["least"]
    ten = np.maximum(ten, rule["least"])
    steep = np.log(np.maximum(hundred, rule["least"]) / ten) / np.log(10)
    _, inverse = scales(
        ten, -air["flux"], air["temperature"], air["pressure"], rule["roughness"]
    )
    letter = np.asarray(golder_stability_class(inverse, rule["roughness"]))
    clock = np.arange(len(ten)) % 24
    noon = np.isin(clock, rule["hours"])
    low = CONFIG["flare"]["height"]
    out = dict(calm=float(calm.mean()), count=int(noon.sum()))
    for burnt in CONFIG["burns"]:
        high = np.zeros(len(ten))
        for k, m in enumerate(LETTERS):
            here = letter == k
            rise = briggs(push_of_flare(burnt), m)
            high[here] = np.asarray(
                rise(np.full(here.sum(), rule["far"]), wind_speed=ten[here])
            )
        high += low
        faster = (np.minimum(high, rule["top"]) / 10) ** steep
        over = high > air["depth"]
        part = lambda v, here: np.quantile(v[here], [0.1, 0.5, 0.9]).tolist()
        out[str(burnt)] = {
            name: dict(
                high=part(high, here),
                faster=part(faster, here),
                over=float(over[here].mean()),
            )
            for name, here in dict(noon=noon, all=np.ones(len(ten), bool)).items()
        }
        pick = np.linspace(0, noon.sum() - 1, rule["points"]).astype(int)
        out[str(burnt)]["points"] = np.stack(
            [air["depth"][noon][pick], high[noon][pick]], 1
        )
    return out


if __name__ == "__main__":
    beta = CONFIG["entrainment"]
    s = float(briggs(1.0, "F").stability_parameter())
    save(
        "rise",
        dict(
            first=(3 / (2 * beta**2)) ** (1 / 3),
            highest=(6 / beta**2) ** (1 / 3),
            stability=s,
            swing=float(np.pi / np.sqrt(s)),  # s, from the ground to the highest point
            gases=gases(),
            burns={str(b): push_of_flare(b) for b in CONFIG["burns"]},
            curves=curves(),
            smells=smells(),
            year=year(),
        ),
    )
