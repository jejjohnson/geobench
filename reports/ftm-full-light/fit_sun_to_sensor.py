"""Tutorial 9.2: sunlight in, down through the layers, off the ground, up again, into
the bands of a satellite; what each stage does, and a test on a real desert."""

import json

import jax.numpy as jnp
import numpy as np
from air import (
    CONFIG as AIR,
    GASES,
    HERE,
    WATER,
    Bands,
    kilograms,
    opacity,
    save,
    standard,
    warm,
)
from continuum import continuum
from fit_slab_or_layers import air_mass as path, ppm_m
from radtrax import ForwardModel
from radtrax.atmosphere import AVOGADRO_PER_MOL, CM2_PER_M2, ViewingGeometry
from radtrax.instrument import BandInstrument
from radtrax.solvers import BeerLambert
from radtrax.surface import Lambertian
from scipy.constants import c as C, h, k
from scipy.interpolate import RegularGridInterpolator

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def black(nm, t):
    """The light of a black ball of the Sun's size at the distance of the Earth, W m-2
    nm-1."""
    x = nm * 1e-9
    return (
        2
        * np.pi
        * h
        * C**2
        / x**5
        / np.expm1(h * C / x / k / t)
        * 1e-9
        * CONFIG["sun_radius"] ** 2
    )


def water(state):
    """The water over a place, cm of liquid."""
    return float(state.column("H2O")) * CM2_PER_M2 / AVOGADRO_PER_MOL * WATER / 10


def through(depths, bands, amounts, paths):
    """The share of the light that each band keeps, for amounts of water (times) and
    paths: (amounts, paths, bands)."""
    wet, dry = depths
    return np.array(
        [
            [
                bands(np.exp(-a * (dry + sum(w * m**p for p, w in enumerate(wet, 1)))))
                for a in paths
            ]
            for m in amounts
        ]
    )


def depths(window, times=1.0, warmer=0.0):
    """Vertical optical depths: water's, split by the first and the second power of its
    amount, and the other gases'. The continuum can be made stronger or left out, and
    the air warmer."""
    air = warm(standard(GASES[window]), warmer)
    table = opacity(window)
    lines = np.asarray(opacity(window, ["H2O"])(air)).sum(0)
    dry = np.asarray(table(air)).sum(0) - lines
    nu = np.asarray(table.nu_cm)
    one = times * np.asarray(continuum(nu, air)).sum(0)
    double = air.with_vmr("H2O", 2 * air.vmr["H2O"])
    two = times * np.asarray(continuum(nu, double)).sum(0)
    # water beside water goes with the square of the amount
    square = (two - 2 * one) / 2
    return (lines + one - square, square), dry


def slope(x, y, craft):
    """The slope of y on x, with a level of its own for each satellite."""
    x, y = (v - np.array([v[craft == c].mean() for c in craft]) for v in (x, y))
    return x @ y / (x @ x)


def lamp():
    """The desert as a lamp: the ratio of two bands on every clear day, measured and
    computed."""
    days = json.loads((HERE / "data/lamp.json").read_text())
    days = [
        d for d in days if sum(e["craft"] == d["craft"] for e in days) > 1
    ]  # one pass says nothing about a slope
    craft = np.array([d["craft"] for d in days])
    w0 = water(standard(GASES["long"]))
    low, high, count = CONFIG["lamp"]["water"]
    amounts = np.linspace(low / w0, high / w0, count)
    paths = np.linspace(*CONFIG["lamp"]["paths"])
    seen = np.array([d["B12"] / d["B11"] for d in days])
    wet = np.array([d["water"] for d in days]) / w0
    a = np.array([path(d["sun"], d["view"]) for d in days])
    out, kept = {}, {}
    models = {"with": {}, "without": {"times": 0.0}, **CONFIG["lamp"]["tries"]}
    crafts = sorted(set(craft))  # each satellite has bands of its own
    for name, how in models.items():
        ln = {}
        for window, band in (("long", "B12"), ("short", "B11")):
            of = [dict(srf=[c, band]) for c in crafts]
            b = Bands(opacity(window).nu_cm, of)
            table = np.log(through(depths(window, **how), b, amounts, paths))
            every = RegularGridInterpolator((amounts, paths), table)((wet, a))
            ln[band] = every[np.arange(len(days)), np.searchsorted(crafts, craft)]
        out[name] = ln["B12"] - ln["B11"]
        kept[name] = {b: float(np.exp(v.mean())) for b, v in ln.items()}
    y = np.log(seen)
    rows = {}
    for name, x in out.items():
        # the ground's own ratio is not known: one number for each satellite; the slope
        # says whether the air is right
        rng = np.random.default_rng(CONFIG["lamp"]["seed"])
        many = [
            slope(x[i], y[i], craft[i])
            for i in rng.integers(0, len(x), (CONFIG["lamp"]["draws"], len(x)))
        ]
        level = {
            c: float(np.exp(np.mean((y - x)[craft == c]))) for c in np.unique(craft)
        }
        ground = np.log([level[c] for c in craft])
        rows[name] = dict(
            x=x.tolist(),
            ground=level,
            slope=float(slope(x, y, craft)),
            range=np.quantile(many, [0.05, 0.95]).tolist(),
            left=float(np.std(y - x - ground)),
            kept=kept[name],
        )
    theirs = {
        b: float(np.mean([d[b] / d[f"{b}_ground"] for d in days]))
        for b in ("B11", "B12")
    }
    return dict(
        esa=theirs,
        days=[d["day"] for d in days],
        craft=craft.tolist(),
        water=[d["water"] for d in days],
        path=a.tolist(),
        seen=seen.tolist(),
        spread=float(np.std(y)),
        models=rows,
    )


if __name__ == "__main__":
    data = np.load(HERE / "data/sun.npz")
    table = opacity("long")
    nu = np.asarray(table.nu_cm)
    nm = 1e7 / nu
    sun = np.interp(nm, data["nm"], data["w"])  # W m-2 nm-1
    air = standard(GASES["long"])
    ground, (down, up) = CONFIG["ground"], CONFIG["angles"]
    a, mu = path(down, up), np.cos(np.deg2rad(down))
    each = {g: np.asarray(opacity("long", [g])(air)).sum(0) for g in GASES["long"]}
    each["H2O"] = each["H2O"] + np.asarray(continuum(nu, air)).sum(0)
    total = sum(each.values())

    centres = np.arange(*CONFIG["channels"]["centre"], CONFIG["channels"]["step"])
    emit = Bands(
        nu, [dict(centre=c, width=CONFIG["channels"]["width"]) for c in centres]
    )
    axis = np.arange(*CONFIG["axis"]["range"], CONFIG["axis"]["step"])
    fine = Bands(nu, [dict(centre=c, width=CONFIG["axis"]["step"]) for c in axis])
    base = sun * mu / np.pi * ground
    top = base * np.exp(-a * total)

    # radtrax's own chain, without the continuum, against the lines above
    model = ForwardModel(
        table,
        BeerLambert(jnp.asarray(sun)),
        BandInstrument(table.nu_cm, jnp.asarray(emit.share)),
    )
    theirs = np.asarray(
        model(air, Lambertian(ground), ViewingGeometry.from_angles(down, up))
    )
    lines = sum(np.asarray(opacity("long", [g])(air)).sum(0) for g in GASES["long"])
    apart = float(np.abs(theirs / emit(base * np.exp(-a * lines)) - 1).max())
    if not apart < 1e-6:
        raise ValueError(f"radtrax and the formula differ: {apart}")

    # every set of gases, for the page: bit 0 methane, 1 water, 2 carbon dioxide, 3
    # nitrous oxide and carbon monoxide
    groups = [["CH4"], ["H2O"], ["CO2"], ["N2O", "CO"]]
    sets = []
    for i in range(16):
        depth = sum(
            (
                sum(each[g] for g in names)
                for j, names in enumerate(groups)
                if i >> j & 1
            ),
            0 * nu,
        )
        sets.append(fine(np.exp(-a * depth)).tolist())
    paths = [path(s, up) for s in CONFIG["suns"]]

    # a plume, and the noise of EMIT
    unit = ppm_m(standard())  # kg m-2 in 1 ppm m
    near = standard(["CH4"])
    # m2 kg-1
    k_ground = np.asarray(opacity("long", ["CH4"])(near))[0] / kilograms(near)[0]
    plumes = {
        str(int(p)): emit(sun * np.exp(-a * (total + p * unit * k_ground)))
        for p in CONFIG["plumes"]
    }
    clean = emit(sun * np.exp(-a * total))
    y = clean * mu / np.pi * ground * 100  # µW cm-2 nm-1 sr-1, as EMIT's noise wants it
    coefficients = [
        np.interp(centres, data["emit"][:, 0], data["emit"][:, i]) for i in (1, 2, 3)
    ]
    noise = np.abs(coefficients[0] * np.sqrt(coefficients[1] + y) + coefficients[2])

    # what is lost when a stage is forgotten
    bands = {n: AIR["satellites"][n] for n in ("Sentinel-2 B12", "EMIT", "TROPOMI")}
    b = Bands(nu, bands.values())
    right = b(top)
    flat = np.exp(-a * total)
    dry = total - each["H2O"]
    changed = {
        "the Sun as a black body": b(
            black(nm, CONFIG["sun_heat"]) * mu / np.pi * ground * flat
        ),
        "the dark lines of the Sun": b(sun) * b(flat) * mu / np.pi * ground,
        "the slant of the sunlight": right / mu,
        "the distance of the Sun in July": right * CONFIG["july"] ** 2,
        "the way down": b(base * np.exp(-total)),
        "the water": b(base * np.exp(-a * dry)),
        "the water between the lines": b(base * np.exp(-a * lines)),
        "the carbon dioxide": b(base * np.exp(-a * (total - each["CO2"]))),
    }
    # the Sun's own lines, in channels as narrow as TROPOMI's
    slits = np.arange(*CONFIG["narrow"]["centre"], CONFIG["narrow"]["step"])
    narrow = Bands(nu, [dict(centre=c, width=CONFIG["narrow"]["width"]) for c in slits])
    smooth = np.polyval(
        np.polyfit(slits - slits.mean(), narrow(sun), 2), slits - slits.mean()
    )

    save(
        "sun_to_sensor",
        dict(
            air_mass=a,
            slant=mu,
            angles=CONFIG["angles"],
            apart=apart,
            water=water(air),
            ground=ground,
            axis=axis.tolist(),
            sun=fine(sun).tolist(),
            black=fine(black(nm, CONFIG["sun_heat"])).tolist(),
            suns=CONFIG["suns"],
            air=[fine(np.exp(-p * total)).tolist() for p in paths],
            centres=centres.tolist(),
            channels_sun=emit(sun).tolist(),
            channels=[
                (emit(sun * np.exp(-p * total)) / emit(sun)).tolist() for p in paths
            ],
            sets=sets,
            noise=[c.tolist() for c in coefficients],
            light=y.tolist(),
            sigma=noise.tolist(),
            plumes={n: (v / clean).tolist() for n, v in plumes.items()},
            budget={
                n: dict(
                    sun=float(s),
                    tilted=float(s * mu),
                    ground=float(s * mu * ground),
                    bounced=float(s * mu * ground / np.pi),
                    top=float(t),
                )
                for n, s, t in zip(bands, b(sun), right, strict=True)
            },
            forgotten={
                n: dict(zip(bands, (v / right - 1).tolist(), strict=True))
                for n, v in changed.items()
            },
            narrow=dict(
                nm=slits.tolist(),
                sun=(narrow(sun) / smooth).tolist(),
                air=narrow(flat).tolist(),
                together=(narrow(sun * flat) / narrow(sun) / narrow(flat) - 1).tolist(),
            ),
            lamp=lamp(),
        ),
    )
