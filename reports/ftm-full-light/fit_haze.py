"""Tutorial 9.4: air and haze that scatter, the light that a satellite sees over grounds
of any brightness, and the methane that somebody reads who forgot the haze."""

import numpy as np
from air import Bands, kilograms, opacity, save, slab, standard
from fit_slab_or_layers import ppm_m
from radtrax.atmosphere import ATM_TO_PA, ViewingGeometry
from scatter import (
    Angles,
    haze_depth,
    henyey_greenstein,
    mixed,
    photons,
    rayleigh,
    seen,
    sky,
)
from scipy.optimize import least_squares

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CH = CONFIG["channels"]
CENTRES = np.arange(*CH["centre"], CH["step"])  # nm
MIDDLE = CENTRES.mean()


class Reader:
    """Somebody who knows the air but no haze: fits a ground (a line in the wavelength),
    the methane and the water."""

    def __init__(self, bands, depths, air_mass):
        self.bands, self.depths, self.a = bands, depths, air_mass
        self.slope = (CENTRES - MIDDLE) / (CENTRES[-1] - CENTRES[0])

    def model(self, x):
        d = self.depths
        light = np.exp(-self.a * (x[2] * d["CH4"] + x[3] * d["H2O"] + d["rest"]))
        return x[0] + x[1] * self.slope + np.log(self.bands(light))

    def slopes(self, x):
        d = self.depths
        light = np.exp(-self.a * (x[2] * d["CH4"] + x[3] * d["H2O"] + d["rest"]))
        y = self.bands(light)
        return np.c_[
            np.ones_like(self.slope),
            self.slope,
            -self.a * self.bands(light * d["CH4"]) / y,
            -self.a * self.bands(light * d["H2O"]) / y,
        ]

    def read(self, y):
        """The methane that this reader finds, over the methane that is there anyway."""
        return least_squares(
            lambda x: self.model(x) - np.log(y),
            [np.log(y.max()), 0, 1, 1],
            self.slopes,
            xtol=1e-12,
            ftol=1e-14,
            gtol=1e-14,
        ).x[2]


def spread(air, name, amount=1.0, nm=MIDDLE):
    """The depth of a haze in each layer: even from the ground up to its top."""
    s = CONFIG["skies"][name]
    inside = np.asarray(air.z_m) < s["top"] * 1e3
    share = np.where(inside, np.asarray(air.dz_m), 0.0)
    return amount * haze_depth(nm, s) * share / share.sum()


if __name__ == "__main__":
    air = standard()
    table = opacity("long")
    nu = np.asarray(table.nu_cm)
    used = (nu > 1e7 / (CENTRES[-1] + 3 * CH["width"])) & (
        nu < 1e7 / (CENTRES[0] - 3 * CH["width"])
    )
    nu = nu[used]
    each = {g: np.asarray(opacity("long", [g])(air))[:, used] for g in ("CH4", "H2O")}
    gas = np.asarray(table(air))[:, used]
    bands = Bands(nu, [dict(centre=c, width=CH["width"]) for c in CENTRES])
    whole = {g: v.sum(0) for g, v in each.items()} | {
        "rest": (gas - each["CH4"] - each["H2O"]).sum(0)
    }

    one = standard(["CH4"])
    near = slab(one, float(one.p_pa[0] / ATM_TO_PA), float(one.t_k[0]))
    k = np.asarray(opacity("long", ["CH4"])(near)).sum(0)[used] / kilograms(one).sum()
    with_plume = gas.copy()
    with_plume[0] += k * CONFIG["plume"] * ppm_m(one)
    ppb = 1e9 * float(one.vmr["CH4"][0])  # the whole column, as a share of the air
    plume_ppb = CONFIG["plume"] * ppm_m(one) / float(kilograms(one).sum()) * ppb

    sun, view = CONFIG["angles"]
    mu0 = float(np.cos(np.deg2rad(sun)))
    reader = Reader(
        bands, whole, float(ViewingGeometry.from_angles(sun, view).air_mass())
    )
    n = CONFIG["streams"]
    angles = Angles(n, mu0)
    grounds = np.geomspace(
        CONFIG["grounds"]["least"],
        CONFIG["grounds"]["most"],
        CONFIG["grounds"]["count"],
    )
    examples = CONFIG["examples"]

    skies, spectra, alone = {}, {}, {}
    clean = [
        reader.read(bands(np.exp(-reader.a * g.sum(0)))) for g in (gas, with_plume)
    ]
    for name, s in CONFIG["skies"].items():
        runs = []
        for amount in CONFIG["amounts"]:
            haze = spread(air, name, amount)
            parts = [
                sky(g, haze, s["keeps"], henyey_greenstein(s["forward"], n), angles)
                for g in (gas, with_plume)
            ]
            look = lambda r, parts=parts: [bands(seen(p, r)) for p in parts]
            read = lambda r, look=look: [(reader.read(y) - 1) * ppb for y in look(r)]
            over = np.array([read(r) for r in grounds])
            named = {e: read(r) for e, r in examples.items()}
            runs.append(
                dict(
                    amount=amount,
                    depth=float(haze.sum()),
                    air=over[:, 0].tolist(),
                    plume=(over[:, 1] - over[:, 0]).tolist(),
                    examples={
                        e: dict(air=v[0], plume=v[1] - v[0]) for e, v in named.items()
                    },
                    # the three numbers in the gap between the lines, where the gases
                    # take least
                    **{
                        part: float(parts[0][part][gas.sum(0).argmin()])
                        for part in ("path", "way", "again")
                    },
                )
            )
            if amount == 1.0:
                # what the light reads that never touched the ground, and what all light
                # reads if none came back to the ground
                once = parts[0] | {"again": 0.0}
                alone[name] = dict(
                    path=(reader.read(bands(parts[0]["path"])) - 1) * ppb,
                    once={
                        e: (reader.read(bands(seen(once, r))) - 1) * ppb
                        for e, r in examples.items()
                    },
                )
                spectra[name] = {e: look(r)[0].tolist() for e, r in examples.items()}
        skies[name] = runs

    # the light without gases, from blue to infrared
    c = CONFIG["colours"]
    nm = np.geomspace(c["least"], c["most"], c["count"])
    colours = {}
    for name, s in {"clear air": None, **CONFIG["skies"]}.items():
        rows = []
        for w in nm:
            r, h = rayleigh(w), haze_depth(w, s) if s else 0.0
            keeps, moments = mixed(
                r, h, s["forward"] if s else 0.0, s["keeps"] if s else 1.0, n
            )
            p = sky(np.zeros((1, 1)), np.array([r + h]), keeps, moments, angles)
            rows.append(
                [r, h, *(float(p[part][0]) for part in ("path", "way", "again"))]
            )
        colours[name] = np.array(rows).T.tolist()

    # photons one by one, and the angles that are needed to agree with them
    ph, dust = CONFIG["photons"], CONFIG["skies"]["desert dust"]
    if abs(haze_depth(MIDDLE, dust) - ph["depth"]) > 0.01:
        raise ValueError("the photons fly through another haze than the dust")
    light, ways, landed, trail = photons(
        np.random.default_rng(ph["seed"]),
        ph["count"],
        ph["bounces"],
        ph["depth"],
        dust["keeps"],
        dust["forward"],
        dust["top"],
        ph["ground"],
        mu0,
        ph["shown"],
    )
    straight = dust["top"] * reader.a  # km
    absorb = np.array(ph["gases"])  # the depth of a gas in the layer
    truth = np.array(
        [
            [(light * np.exp(-g / dust["top"] * ways))[m].sum() for g in absorb]
            for m in (landed | True, ~landed)
        ]
    )
    compare = []
    for count in CONFIG["compare"]:
        p = sky(
            absorb[None],
            np.array([ph["depth"]]),
            dust["keeps"],
            henyey_greenstein(dust["forward"], count),
            Angles(count, mu0),
        )
        compare.append(
            dict(
                angles=count,
                all=(seen(p, ph["ground"]) / truth[0] - 1).tolist(),
                path=(p["path"] / truth[1] - 1).tolist(),
            )
        )
    edges = np.linspace(0, 3, 61)  # in straight ways
    hist = lambda m: (
        np.histogram(ways[m] / straight, edges, weights=light[m])[0] / light.sum()
    ).tolist()

    suns = []
    for angle in CONFIG["suns"]:
        a = Angles(n, float(np.cos(np.deg2rad(angle))))
        r = Reader(
            bands, whole, float(ViewingGeometry.from_angles(angle, view).air_mass())
        )
        p = sky(
            gas,
            spread(air, "desert dust"),
            dust["keeps"],
            henyey_greenstein(dust["forward"], n),
            a,
        )
        suns.append(
            [angle, *((r.read(bands(seen(p, g))) - 1) * ppb for g in examples.values())]
        )
    save(
        "haze",
        dict(
            centres=CENTRES.tolist(),
            ppb=ppb,
            plume_ppb=plume_ppb,
            clean=[(clean[0] - 1) * ppb, (clean[1] - clean[0]) * ppb],
            grounds=grounds.tolist(),
            examples=examples,
            skies=skies,
            spectra=spectra,
            alone=alone,
            clear={
                e: (r * bands(np.exp(-reader.a * gas.sum(0)))).tolist()
                for e, r in examples.items()
            },
            nm=nm.tolist(),
            colours=colours,
            rayleigh=float(rayleigh(MIDDLE)),
            suns=suns,
            photons=dict(
                light=[float(light.sum()), float(light[~landed].sum())],
                trail=[[[round(x, 3), round(z, 3)] for x, z in t] for t in trail],
                edges=edges.tolist(),
                ground=hist(landed),
                haze=hist(~landed),
                straight=straight,
                mean=[
                    float((light * ways)[m].sum() / light[m].sum() / straight)
                    for m in (landed, ~landed)
                ],
                compare=compare,
                absorb=absorb.tolist(),
            ),
        ),
    )
