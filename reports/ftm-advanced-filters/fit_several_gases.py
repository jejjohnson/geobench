"""Tutorial 13.7: methane beside the other gases of a flare, in one fit."""

import jax.numpy as jnp
import numpy as np
from hunt import Leaks, Scene, even, save
from radtrax import ForwardModel
from radtrax.instrument import BandInstrument
from radtrax.retrieval.matched_filter import unit_absorption_target
from radtrax.solvers import BeerLambert
from radtrax.surface import Lambertian
from scene import read_scene
from scipy.ndimage import uniform_filter
from target import METHANE, Fingerprint

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GASES = CONFIG["gases"]


def fingerprints(print_, gases):
    """What one ppm m of each gas at the ground adds to ln(light), (gas, channel)."""
    model = ForwardModel(
        print_.table,
        BeerLambert(jnp.asarray(print_.sunlight)),
        BandInstrument(print_.table.nu_cm, jnp.asarray(print_.bands.share)),
    )
    amount = print_.unit / METHANE  # mol m-2 in 1 ppm m, the same for every gas
    return np.array(
        [
            np.asarray(
                unit_absorption_target(
                    model, print_.air, Lambertian(1.0), print_.angles, gas=gas
                )
            )
            * amount
            for gas in gases
        ]
    )


def together(targets, inverse):
    """The weights that read each gas with the others allowed for, a row each, and the
    noise they expect."""
    spread = np.linalg.inv(targets @ inverse @ targets.T)
    return spread @ targets @ inverse, np.sqrt(np.diag(spread))


if __name__ == "__main__":
    s = Scene("desert")
    data = read_scene("desert", *CONFIG["window"])
    nm = data.wavelength.values
    angles = [float(data[f"{of}_zenith"].median()) for of in ("sun", "sensor")]
    wide = Fingerprint(nm, data.width.values, *angles)
    targets = fingerprints(wide, GASES)
    x = even(np.log(data.radiance.values), s.clean)
    x = x - x[s.clean].mean(0)
    covariance = np.cov(x[s.clean].T)

    def table(some):
        inverse = np.linalg.inv(covariance[np.ix_(some, some)])
        t = targets[:, some]
        weights, noise = together(t, inverse)
        alone = np.einsum("gi,ij,gj->g", t, inverse, t) ** -0.5
        single = t[0] @ inverse * alone[0] ** 2
        return dict(
            channels=int(some.sum()),
            alone=dict(zip(GASES, alone.tolist(), strict=True)),
            joint=dict(zip(GASES, noise.tolist(), strict=True)),
            # ppm m of methane that a filter for methane alone sees in 1 ppm m of a gas
            taken=dict(zip(GASES, (t @ single).tolist(), strict=True)),
            # the same if the weights are the fingerprint and know no ground
            naive=dict(zip(GASES, (t @ t[0] / (t[0] @ t[0])).tolist(), strict=True)),
        )

    everything = np.ones(len(nm), bool)
    inverse = np.linalg.inv(covariance)
    first = [0, *(GASES.index(g) for g in ("CO2", "CO"))]
    weights, noise = together(targets[first], inverse)
    single = targets[0] @ inverse / (targets[0] @ inverse @ targets[0])
    pairs = {
        "+".join(["CH4", *more]): float(
            together(targets[[0, *(GASES.index(g) for g in more)]], inverse)[1][0]
        )
        for more in ((), ("CO2",), ("H2O",), ("CO",), ("N2O",), ("CO2", "CO"))
    }

    # the weights for carbon monoxide if all gases are fitted, and if the light may also
    # have a slope across the window
    co = GASES.index("CO")
    all_five = together(targets, inverse)[0][co]
    tilt = (nm - nm.mean()) / np.ptp(nm) / CONFIG["mean"]
    sloped = together(np.vstack([targets[first], tilt]), inverse)[0][2]

    def look(values, mine):
        """The mean reading over the pixels of a plume: methane alone, and the joint
        fit's methane, carbon dioxide and carbon monoxide."""
        read = values[mine]
        return dict(
            pixels=int(mine.sum()),
            single=float((read @ single).mean()),
            **{
                g: float((read @ w).mean())
                for g, w in zip(("CH4", "CO2", "CO"), weights, strict=True)
            },
            # the carbon monoxide of richer fits
            five=float((read @ all_five).mean()),
            slope=float((read @ sloped).mean()),
        )

    # the published plumes, and plumes of pure methane in clean ground
    north, south, west, east = CONFIG["box"]
    real = []
    for p in s.published:
        box = tuple(
            slice(max(p[a] - n, 0), p[a] + m)
            for a, n, m in (("row", north, south), ("column", west, east))
        )
        mine = (x[box] @ single > CONFIG["rich"]) & ~s.clean[box]
        if mine.sum() >= CONFIG["least"]:
            real.append(dict(name=p["name"]) | look(x[box], mine))
    rates = [p["rate"] for p in s.published]
    one = Leaks(s, CONFIG["seed"], CONFIG["into"])
    rate = float(np.median(rates))
    strengths = np.resize(rates, one.count)
    gas = one.gas * np.r_[0, strengths][one.names]
    dark = np.log(wide.kept(s.gas))
    added = s.darker(gas, dark)
    made = []
    for k in range(1, one.count + 1):
        mine = (one.names == k) & ((x + added) @ single > CONFIG["rich"])
        if mine.sum() >= CONFIG["least"]:
            made.append(look(x + added, mine))

    # how much carbon dioxide patches of clean ground seem to hold, as large as a plume
    side = CONFIG["patch"]
    whole = uniform_filter(s.clean.astype(float), side) > 1 - 1e-9
    patches = uniform_filter(np.where(s.clean, x @ weights[1], 0), side)[whole]

    # a flare: the part that burns becomes as much carbon dioxide and twice the water
    flare = CONFIG["flare"]
    burned, left = flare["burned"], 1 - flare["burned"]
    methane = one.gas * flare["gas"] * left
    inside = one.names > 0
    peak = float(
        np.median([methane[one.names == k].max() for k in range(1, one.count + 1)])
    )
    amounts = dict(CH4=peak, CO2=peak * burned / left, H2O=2 * peak * burned / left)
    full = table(everything)
    save(
        "several_gases",
        dict(
            nm=nm.tolist(),
            gases=GASES,
            targets=targets.tolist(),
            table=full,
            window=table(nm > s.nm[0] - 1),
            pairs=pairs,
            trio=dict(zip(("CH4", "CO2", "CO"), noise.tolist(), strict=True)),
            single=float((targets[0] @ inverse @ targets[0]) ** -0.5),
            weights=dict(single=single.tolist(), joint=weights.tolist()),
            real=real,
            made=made,
            patches=dict(
                side=side,
                spread=float(patches.std()),
                ends=np.quantile(patches, [0, 0.01, 0.99, 1]).tolist(),
            ),
            median=rate,
            flare=flare
            | dict(
                amounts=amounts,
                fakes={g: amounts[g] * full["taken"][g] for g in ("CO2", "H2O")},
                pixels=float(inside.sum() / one.count),
                unit=s.unit,
            ),
            mean=CONFIG["mean"],
        ),
    )
