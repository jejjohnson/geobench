"""Methane's fingerprint in the channels of a scene, from the full light model of
chapter 9: 49 layers, five gases, the water between the lines, the Sun and the angles."""

import sys
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-full-light"))  # the light model of chapter 9

from air import GASES, METHANE, Bands, kilograms, opacity, standard  # noqa: E402
from continuum import continuum  # noqa: E402
from plumax.obs import ppm_m_to_column_mass  # noqa: E402
from radtrax import ForwardModel  # noqa: E402
from radtrax.atmosphere import ViewingGeometry  # noqa: E402
from radtrax.instrument import BandInstrument  # noqa: E402
from radtrax.retrieval.matched_filter import unit_absorption_target  # noqa: E402
from radtrax.solvers import BeerLambert  # noqa: E402
from radtrax.surface import Lambertian  # noqa: E402


SUN = HERE.parent / "ftm-full-light/data/sun.npz"


class Fingerprint:
    """What methane at the ground takes from the light of each channel.

    `water` and `methane` are times the standard atmosphere, `pressure` is times the
    standard pressure at every height, for places above the sea.
    """

    def __init__(
        self, centres, widths, sun, view, *, water=1.0, methane=1.0, pressure=1.0
    ):
        air = standard(GASES["long"])
        air = air.with_vmr("H2O", water * air.vmr["H2O"] / pressure)
        air = air.with_vmr("CH4", methane * air.vmr["CH4"])
        self.air = squeezed(air, pressure)
        self.table = opacity("long")
        nu = np.asarray(self.table.nu_cm)
        self.angles = ViewingGeometry.from_angles(sun, view)
        self.path = float(self.angles.air_mass())
        self.bands = Bands(
            nu,
            [
                {"centre": float(c), "width": float(w)}
                for c, w in zip(centres, widths, strict=True)
            ],
        )
        with np.load(SUN) as f:
            sunlight = np.interp(1e7 / nu, f["nm"], f["w"])
        # the water between the lines doesn't know the methane: it is a dimmer Sun
        between = np.asarray(continuum(nu, self.air)).sum(0)
        self.sunlight = sunlight * np.exp(-self.path * between)
        self.unit = float(  # kg m-2 in 1 ppm m, at the ground
            ppm_m_to_column_mass(
                1.0,
                pressure_pa=float(self.air.p_pa[0]),
                temperature_k=float(self.air.t_k[0]),
            )
        )

    def faint(self):
        """The slope of ln(light) with the gas, for the first bit of it, per ppm m."""
        model = ForwardModel(
            self.table,
            BeerLambert(jnp.asarray(self.sunlight)),
            BandInstrument(self.table.nu_cm, jnp.asarray(self.bands.share)),
        )
        slope = unit_absorption_target(model, self.air, Lambertian(1.0), self.angles)
        return np.asarray(slope) * self.unit / METHANE  # from mol m-2

    def kept(self, amounts):
        """The share of the light that each channel keeps with a plume of so many
        ppm m, (amounts, channels)."""
        depth = np.asarray(self.table(self.air)).sum(0)
        alone = np.asarray(opacity("long", ["CH4"])(self.air))[0]
        k = alone / kilograms(self.air)[0]  # m2 kg-1, in the lowest layer
        light = self.sunlight * np.exp(-self.path * depth)
        plume = [
            self.bands(light * np.exp(-self.path * k * self.unit * x)) for x in amounts
        ]
        return np.array(plume) / self.bands(light)


def squeezed(air, times):
    """The same heights and gases at another pressure."""
    return eqx.tree_at(lambda s: s.p_pa, air, air.p_pa * times)
