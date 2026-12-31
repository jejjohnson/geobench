"""Tutorial 9.1: the standard atmosphere in layers, the voice of each layer, their sum,
and how many layers are enough."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from air import (
    CONFIG as AIR,
    Bands,
    kilograms,
    merged,
    opacity,
    save,
    slab,
    standard,
    warm,
)
from radtrax import ForwardModel
from radtrax.atmosphere import ATM_TO_PA, AVOGADRO_PER_MOL, CM2_PER_M2, ViewingGeometry
from radtrax.instrument import BandInstrument
from radtrax.solvers import BeerLambert
from radtrax.surface import Lambertian

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def half_width(nu, k):
    """The half width at half of its height of the tallest line in a piece of spectrum,
    cm-1, by its two sides."""
    top = k.argmax()
    right = top + np.flatnonzero(k[top:] < k[top] / 2)[0]
    left = top - np.flatnonzero(k[: top + 1][::-1] < k[top] / 2)[0]
    cross = lambda i, j: np.interp(k[top] / 2, [k[i], k[j]], [nu[i], nu[j]])
    return float(cross(right, right - 1) - cross(left, left + 1)) / 2


if __name__ == "__main__":
    air = standard(["CH4"])
    gas = opacity("long", ["CH4"])
    nu = np.asarray(gas.nu_cm)
    depth = np.asarray(
        gas(air)
    )  # τ of each layer, from the ground up                       (49, G)
    names = ["band", *CONFIG["colours"]]
    bands = Bands(nu, [AIR["band"], *CONFIG["colours"].values()])
    lost = lambda state: 1 - bands(np.exp(-np.asarray(gas(state)).sum(axis=0)))
    whole = lost(air)

    kg, weight = kilograms(air), np.asarray(air.air_column())
    z, dz = np.asarray(air.z_m) / 1e3, np.asarray(air.dz_m) / 1e3
    near = np.abs(nu - CONFIG["close"]["centre"]) <= CONFIG["close"]["width"] / 2 + 1e-6
    k = depth / kg[:, None]  # m2 kg-1
    chosen = [int(np.argmin(np.abs(z - dz / 2 - a))) for a in CONFIG["altitudes"]]

    # the same through radtrax's whole model: a white ground, the Sun and the satellite
    # straight above, so twice the way
    model = ForwardModel(
        gas, BeerLambert(), BandInstrument(jnp.asarray(nu), jnp.asarray(bands.share))
    )
    theirs = np.pi * np.asarray(
        eqx.filter_jit(model)(air, Lambertian(1.0), ViewingGeometry(1.0, 1.0))
    )
    ours = bands(np.exp(-2 * depth.sum(axis=0)))
    apart = float(np.abs(theirs - ours).max())
    if not apart < 1e-9:  # nan too
        raise ValueError(f"radtrax and the sum over the layers are {apart} apart")

    n_total = weight.sum() * CM2_PER_M2 / AVOGADRO_PER_MOL
    from_top = np.cumsum(depth[::-1], axis=0)[
        ::-1
    ]  # the depth of a layer and all above it
    save(
        "layers",
        dict(
            apart=apart,
            z=z.tolist(),
            dz=dz.tolist(),
            p=(np.asarray(air.p_pa) / ATM_TO_PA).tolist(),
            t=np.asarray(air.t_k).tolist(),
            grams=(1e3 * kg).tolist(),
            total=float(1e3 * kg.sum()),
            air_mol_m2=float(n_total),
            half=float(np.interp(0.5, np.cumsum(weight) / weight.sum(), z + dz / 2)),
            nu=nu[near].tolist(),
            k=np.round(k[:, near], 4).tolist(),
            tau=np.round(depth[:, near], 6).tolist(),
            chosen=[
                dict(
                    z=float(z[i] - dz[i] / 2),
                    p=float(air.p_pa[i] / ATM_TO_PA),
                    t=float(air.t_k[i]),
                    grams=float(1e3 * kg[i]),
                    top=float(k[i, near].max()),
                    width=half_width(nu[near], k[i, near]),
                    area=float(k[i, near].sum() * (nu[1] - nu[0])),
                    wide=float(k[i] @ bands.share[0]),
                )
                for i in chosen
            ],
            names=names,
            lost=whole.tolist(),
            peak=dict(
                nu=float(nu[near][depth[:, near].sum(0).argmax()]),
                tau=float(depth[:, near].sum(0).max()),
            ),
            down=[
                (1 - bands(np.exp(-t))).tolist() for t in from_top
            ],  # what is lost above the bottom of each layer
            counts=[
                [c, *(lost(merged(air, c)) / whole - 1).tolist()]
                for c in CONFIG["counts"]
            ],
            slab=(lost(slab(air)) / whole - 1).tolist(),
            close={
                w: np.round(np.asarray(gas(one)).sum(axis=0)[near], 6).tolist()
                for w, one in {"slab": slab(air), "middle": merged(air, 1)}.items()
            },  # τ
            pressures=[
                [p, *lost(slab(air, p, float(merged(air, 1).t_k[0]))).tolist()]
                for p in CONFIG["pressures"]
            ],
            mean=dict(
                p=float(merged(air, 1).p_pa[0] / ATM_TO_PA),
                t=float(merged(air, 1).t_k[0]),
            ),
            warmer=[
                [by, *(lost(warm(air, by)) / whole - 1).tolist()]
                for by in CONFIG["warmer"]
            ],
        ),
    )
