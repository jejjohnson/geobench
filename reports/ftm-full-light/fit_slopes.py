"""Tutorial 9.5, the first half: how much each band moves when one layer gets more
methane."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from air import CONFIG as AIR, GASES, Bands, kilograms, opacity, save, standard
from radtrax import ForwardModel
from radtrax.atmosphere import ATM_TO_PA, ViewingGeometry
from radtrax.instrument import BandInstrument
from radtrax.solvers import BeerLambert
from radtrax.surface import Lambertian

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    geometry = ViewingGeometry.from_angles(*CONFIG["angles"])
    A = float(geometry.air_mass())
    every = AIR["satellites"] | CONFIG["bands"]
    out, apart = {}, {}
    for window, gases in GASES.items():
        air = standard(gases)
        kg = kilograms(air)  # kg m-2 in each layer
        table = opacity(window)
        names = [n for n, b in every.items() if b["window"] == window]
        bands = Bands(table.nu_cm, [every[n] for n in names])
        model = ForwardModel(
            table, BeerLambert(), BandInstrument(table.nu_cm, jnp.asarray(bands.share))
        )

        def log_light(times, model=model, air=air):
            """ln y of each band, with the methane of each layer times a number."""
            return jnp.log(
                model(
                    air.with_vmr("CH4", air.vmr["CH4"] * times),
                    Lambertian(1.0),
                    geometry,
                )
            )

        ones = jnp.ones(air.n_layers)
        J = np.asarray(
            eqx.filter_jit(jax.jacrev(log_light))(ones)
        )  # d ln y_b / d ln X_l            (B, L)
        # by hand: −A ⟨τ_l light⟩ / ⟨light⟩
        light = np.exp(-A * np.asarray(table(air)).sum(0))
        depth = np.asarray(opacity(window, ["CH4"])(air))
        by_hand = -A * bands(light * depth).T / bands(light)[:, None]
        run, h, chosen = eqx.filter_jit(log_light), CONFIG["step"], CONFIG["stepped"]
        steps = np.stack(
            [
                np.asarray(run(ones.at[l].add(h)) - run(ones.at[l].add(-h))) / (2 * h)
                for l in chosen
            ],
            1,
        )
        apart[window] = dict(
            by_hand=float(np.abs(J / by_hand - 1).max()),
            steps=float(np.abs(J[:, chosen] / steps - 1).max()),
        )
        for name, row in zip(names, J, strict=True):
            per_kg = (
                -row / kg
            )  # the share of the light that one more kg m-2 in this layer takes
            out[name] = dict(
                per_kg=per_kg.tolist(),
                whole=float(-row.sum()),
                mean=float(np.average(per_kg, weights=kg)),
            )
    if not max(v["by_hand"] for v in apart.values()) < 1e-6:
        raise ValueError(f"the slopes of JAX and the formula differ: {apart}")
    save(
        "slopes",
        dict(
            air_mass=A,
            apart=apart,
            z=(np.asarray(air.z_m) / 1e3).tolist(),
            p=(np.asarray(air.p_pa) / ATM_TO_PA).tolist(),
            kg=kg.tolist(),
            bands=out,
        ),
    )
