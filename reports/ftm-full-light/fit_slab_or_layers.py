"""Tutorial 9.3: what one slab gets wrong, for six bands of five satellites, for clean
air and for a plume."""

import numpy as np
from air import (
    CONFIG as AIR,
    GASES,
    Bands,
    kilograms,
    merged,
    opacity,
    save,
    slab,
    standard,
)
from plumax.obs import ppm_m_to_column_mass
from radtrax.atmosphere import ATM_TO_PA, ViewingGeometry
from scipy.optimize import brentq

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
air_mass = lambda sun, view: float(ViewingGeometry.from_angles(sun, view).air_mass())
A = air_mass(*CONFIG["angles"])


def ppm_m(state):
    """1 ppm m in the air of the lowest layer, kg m-2."""
    return float(
        ppm_m_to_column_mass(
            1.0, pressure_pa=float(state.p_pa[0]), temperature_k=float(state.t_k[0])
        )
    )


def satellites(window, gases, axis):
    """What every way makes of clean air and of plumes, for the bands in a window."""
    table = opacity(window)
    methane = opacity(window, ["CH4"])
    whole = standard(gases)
    # the air that a plume is in
    near = slab(whole, float(whole.p_pa[0] / ATM_TO_PA), float(whole.t_k[0]))
    one = merged(whole, 1)
    mean = (float(one.p_pa[0] / ATM_TO_PA), float(one.t_k[0]))
    middle = slab(whole, *mean)

    def depth(provider, state):
        return np.asarray(provider(state)).sum(0)

    def k(state):
        """How strongly a kilogram of methane absorbs in a slab, m2 kg-1."""
        return depth(methane, state) / kilograms(state).sum()

    models = {  # the depth of the air, and the k of a plume in it
        "layers": (depth(table, whole), k(near)),
        "slab": (depth(table, slab(whole)), k(slab(whole))),
        "middle": (depth(table, middle), k(middle)),
        "two": (depth(table, middle), k(near)),
    }
    alone = {"layers": whole, "slab": slab(whole), "middle": middle}
    alone = {way: depth(methane, state) for way, state in alone.items()}
    few = {c: depth(methane, merged(whole, c)) for c in CONFIG["counts"]}
    pressed = {p: depth(methane, slab(whole, p, mean[1])) for p in CONFIG["pressures"]}
    counted = {c: depth(table, merged(whole, c)) for c in CONFIG["counts"]}
    unit = ppm_m(whole)
    names = [n for n, s in AIR["satellites"].items() if s["window"] == window]
    bands = Bands(table.nu_cm, [AIR["satellites"][n] for n in names])

    def light(tau, a=A):
        return bands(np.exp(-a * tau))  # (bands,)

    def shadow(tau, k, x, a=A):
        """The share of the light that a plume of x ppm m takes, (bands,)."""
        return 1 - light(tau + k * x * unit, a) / light(tau, a)

    signal = {
        way: np.array([shadow(*model, x) for x in axis])
        for way, model in models.items()
    }
    plume, view = CONFIG["plume"], CONFIG["angles"][1]
    truth = shadow(*models["layers"], plume)
    dark = {way: 1 - light(tau) for way, tau in alone.items()}

    def misread(way, b):
        """The error of every plume of the axis, None where it leaves the axis."""
        got = np.interp(
            signal["layers"][:, b],
            signal[way][:, b],
            np.log(axis),
            left=np.nan,
            right=np.nan,
        )
        return [
            None if np.isnan(g) else float(np.exp(g) / x - 1)
            for g, x in zip(got, axis, strict=True)
        ]

    def column(tau, b):
        """The error of the methane of the whole column, read from its darkness."""
        goal = light(alone["layers"])[b]
        return brentq(lambda x: light(x * tau)[b] - goal, 0.1, 10.0) - 1

    def exact(way, b, a=A):
        """The error of the plume of the tables."""
        goal = shadow(*models["layers"], plume, a)[b]
        x = brentq(lambda x: shadow(*models[way], x, a)[b] - goal, 1.0, 1e5)
        return x / plume - 1

    def satellite(b):
        tau = models["layers"][0]
        suns = [(s, air_mass(s, view)) for s in CONFIG["suns"]]
        return dict(
            gas={way: float(d[b]) for way, d in dark.items()},
            all={way: float(1 - light(t)[b]) for way, (t, _) in models.items()},
            gas_error={
                way: float(dark[way][b] / dark["layers"][b] - 1)
                for way in ("slab", "middle")
            },
            pressures=[
                [p, float((1 - light(t)[b]) / dark["layers"][b] - 1)]
                for p, t in pressed.items()
            ],
            column={way: column(alone[way], b) for way in ("slab", "middle")},
            column_counts=[[c, column(t, b)] for c, t in few.items()],
            signal=float(truth[b]),
            at={way: exact(way, b) for way in ("slab", "middle", "two")},
            read={way: misread(way, b) for way in ("slab", "middle", "two")},
            counts=[
                [c, float((1 - light(t)[b]) / (1 - light(tau)[b]) - 1)]
                for c, t in counted.items()
            ],
            plume_counts=[
                [c, float(shadow(t, models["layers"][1], plume)[b] / truth[b] - 1)]
                for c, t in counted.items()
            ],
            suns=[[s, exact("slab", b, a), exact("two", b, a)] for s, a in suns],
        )

    found = {name: satellite(b) for b, name in enumerate(names)}
    return found, dict(mean=mean, ppm_m=unit)


if __name__ == "__main__":
    ax = CONFIG["plumes"]
    axis = np.geomspace(ax["least"], ax["most"], ax["count"])
    out, windows = {}, {}
    for window, gases in GASES.items():
        found, windows[window] = satellites(window, gases, axis)
        out |= found
    save(
        "slab_or_layers",
        dict(air_mass=A, axis=axis.tolist(), windows=windows, satellites=out),
    )
