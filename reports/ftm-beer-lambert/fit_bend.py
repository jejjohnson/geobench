"""Tutorial 8.2: a straight line, a line in the logarithm, and the exact law, for a plume over the air that is there."""

import numpy as np
from gas import CONFIG as GAS
from gas import (
    HERE,
    METHANE,
    PATH,
    PPM_M,
    PRESENT,
    SLAB,
    Band,
    absorption,
    save,
    slant_axis,
    table,
)
from plume import column, pixels
from radtrax.atmosphere import ViewingGeometry
from radtrax.slab import build_nb_lut, forward_maclaurin, forward_nonlinear, forward_taylor, lookup_nb
from scipy.optimize import brentq

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
A = float(ViewingGeometry.from_angles(*CONFIG["angles"]).air_mass())


class Reader:
    """What a band says about a plume, and what each way of reading makes of it."""

    def __init__(self, band):
        self.band, self.before = band, float(band.light(A * PRESENT))
        self.k, self.k_empty = band.mean(A * PRESENT), band.mean()
        self.axis = slant_axis()
        self.ratio = band.light(A * PRESENT + self.axis) / self.before

    def signal(self, extra):
        """I / I_0 for extra gas in kg m-2, over the air that is there."""
        return self.band.light(A * (PRESENT + np.asarray(extra))) / self.before

    def read(self, ratio):
        """The extra gas, kg m-2, by each way."""
        return dict(
            taylor=(1 - ratio) / (A * self.k),
            maclaurin=(1 - ratio) / (A * self.k_empty),
            log=-np.log(ratio) / (A * self.k),
            exact=np.interp(-ratio, -self.ratio, self.axis) / A,
        )

    def limit(self, way, share):
        """The plume, ppm m, that a way reads too low by a share; None beyond a million."""
        off = lambda p: self.read(self.signal(p * PPM_M))[way] / (p * PPM_M) - 1 + share
        return brentq(off, 1.0, 1e6) if off(1e6) < 0 else None


def one_colour(kept, nu, k):
    """The three models of radtrax.slab against each other, at the colour of the band's middle line."""
    middle = 1e7 / GAS["band"]["centre"]
    near = np.abs(nu - middle) < CONFIG["colour"]["within"]
    at = np.flatnonzero(near)[k[near].argmax()]
    state = dict(T_K=SLAB["temperature"], p_atm=SLAB["pressure"], path_length_cm=PATH, amf=A)
    total = np.linspace(0, CONFIG["colour"]["most"], CONFIG["colour"]["count"]) * GAS["vmr"]
    call = lambda f, **more: [float(f(kept, nu[at : at + 1], vmr=v, **state, **more).transmittance[0]) for v in total]
    return dict(
        nu=nu[at], k=k[at], times=(total / GAS["vmr"]).tolist(), exact=call(forward_nonlinear),
        maclaurin=call(forward_maclaurin), taylor=call(forward_taylor, vmr_background=GAS["vmr"]),
    )


def look_up(kept, reader):
    """radtrax's table of the band's brightness: its error against the integral."""
    options = dict(T_K=SLAB["temperature"], p_atm=SLAB["pressure"], amf=A, background_column=PRESENT / METHANE)
    test = np.geomspace(CONFIG["test"]["least"], CONFIG["most"], CONFIG["test"]["count"])  # mol m-2
    truth = reader.signal(test * METHANE)
    errors = {}
    for count in CONFIG["tables"]:
        made = build_nb_lut(kept, reader.band.sensor, max_delta_column=CONFIG["most"], n_grid=count, **options)
        errors[count] = float(np.abs(lookup_nb(test[None], made)[0] - truth).max())
    return dict(errors=errors, colours=int(reader.band.k.size))


def picture(reader, base, truth, rate):
    """What each way makes of the picture of a plume: the whole mass and the richest pixel, against the truth."""
    ratio = pixels(reader.signal(base * rate))
    said = reader.read(ratio)
    return dict(
        rate=float(rate), top=float(truth.max() * rate / PPM_M), darkest=float(1 - ratio.min()),
        mass={w: float(v.sum() / (truth.sum() * rate) - 1) for w, v in said.items()},
        at_top={w: float(v.flat[truth.argmax()] / (truth.max() * rate) - 1) for w, v in said.items()},
    )


if __name__ == "__main__":
    kept = table()
    nu, k = absorption(kept)
    readers = {name: Reader(Band(nu, k, GAS[name])) for name in ("band", "line", "between")}
    wide = readers["band"]
    ax = CONFIG["axis"]
    axis = np.geomspace(ax["least"], ax["most"], ax["count"])
    plumes = np.array(CONFIG["plumes"])
    curves, rows, limits, second = {}, {}, {}, {}
    for name, r in readers.items():
        said = r.read(r.signal(axis * PPM_M))
        curves[name] = {w: (v / PPM_M / axis - 1).tolist() for w, v in said.items()}
        said = r.read(r.signal(plumes * PPM_M))
        rows[name] = {w: (v / PPM_M / plumes - 1).tolist() for w, v in said.items()}
        limits[name] = {w: r.limit(w, CONFIG["tolerance"]) for w in ("taylor", "log")}
        # the first term that the line leaves out: half of A (mean of k²) / (mean of k) times the plume
        spread = r.band.mean(A * PRESENT, 2) / r.k
        second[name] = 2 * CONFIG["tolerance"] / (A * spread) / PPM_M

    base = column(1.0)  # for 1 kg h-1, kg m-2, in cells
    truth = pixels(base)
    ev = CONFIG["every_rate"]
    seen = [picture(wide, base, truth, rate) for rate in CONFIG["rates"]]
    every = [picture(wide, base, truth, rate) for rate in np.geomspace(ev["least"], ev["most"], ev["count"])]
    slope = lambda p: A * wide.signal(p * PPM_M) * wide.band.mean(A * (PRESENT + p * PPM_M))
    save(
        "bend",
        dict(
            air_mass=A, present=PRESENT, ppm_m=PPM_M, k=wide.k, k_empty=wide.k_empty,
            before=wide.before, axis=axis.tolist(), curves=curves, plumes=plumes.tolist(), rows=rows,
            dark={n: (1 - r.signal(plumes * PPM_M)).tolist() for n, r in readers.items()},
            limits=limits, second=second, colour=one_colour(kept, nu, k), table=look_up(kept, wide),
            noise=[CONFIG["noise"] / slope(p) / PPM_M for p in plumes],
            ratio_axis=wide.axis.tolist(), ratio=wide.ratio.tolist(), pictures=seen, every=every,
        ),
    )
    np.savez_compressed(HERE / "fits/bend.npz", base=base, truth=truth)
