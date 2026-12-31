"""Tutorial 8.1: one slab of gas, from one sheet to a band, and back from the light to the gas."""

import numpy as np
from gas import CONFIG as GAS
from gas import PATH, PPM_M, PRESENT, SLAB, Band, absorption, save, slant_axis, table
from radtrax.slab import forward_nonlinear

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def growth(band):
    """How dark a band gets with more gas, and the power that the darkness grows with."""
    g = CONFIG["growth"]
    times = np.geomspace(g["least"], g["most"], g["count"])
    dark = 1 - band.light(times * PRESENT)
    return times, dark, np.gradient(np.log(dark), np.log(times))


def back(band, dark):
    """The gas that makes a band so dark, kg m-2, from the band's curve."""
    axis = slant_axis()
    return np.interp(dark, 1 - band.light(axis), axis)


if __name__ == "__main__":
    kept = table()
    nu, k = absorption(kept)
    middle, wide = CONFIG["window"]
    inside = np.abs(nu - middle) <= wide / 2
    band = Band(nu, k, GAS["band"])
    amounts = np.array(CONFIG["amounts"])

    # the same slab through radtrax: its state is a share of the molecules and a path
    theirs = forward_nonlinear(
        kept, nu[inside], T_K=SLAB["temperature"], p_atm=SLAB["pressure"],
        vmr=GAS["vmr"], path_length_cm=PATH, amf=1.0,
    )
    ours = np.exp(-k[inside] * PRESENT)
    apart = float(np.abs(theirs.transmittance - ours).max())
    if not apart < 1e-6:  # nan too
        raise ValueError(f"radtrax and the formula are {apart} apart")

    times, dark, power = growth(band)
    light = band.light(amounts * PRESENT)
    seen = 1 - light
    noise = CONFIG["noise"]
    slope = light * np.array([band.mean(a * PRESENT) for a in amounts])
    one = band.mean()  # the mean k, for whoever takes the band for one colour
    strongest = k[inside].argmax()
    save(
        "slab",
        dict(
            present=PRESENT, ppm_m=PPM_M, apart=apart, path_km=PATH / 1e5,
            nu=nu[inside].tolist(), k=k[inside].tolist(),
            peak=dict(nu=nu[inside][strongest], k=k[inside][strongest], light=ours[strongest]),
            least=dict(nu=nu[inside][k[inside].argmin()], k=k[inside].min(), light=ours.max()),
            sheets=[[n, (1 - 1 / n) ** n] for n in CONFIG["sheets"]],
            mean_k=one, amounts=amounts.tolist(), light=light.tolist(),
            window=[float(np.exp(-k[inside] * a * PRESENT).mean()) for a in amounts],
            times=times.tolist(), dark=dark.tolist(), power=power.tolist(),
            naive=(-np.log(light) / one / PRESENT).tolist(),
            straight=(seen / one / PRESENT).tolist(),
            error=(noise / slope / PRESENT / amounts).tolist(),
            returned=(back(band, seen) / PRESENT).tolist(),
            slant=slant_axis().tolist(), curve=band.light(slant_axis()).tolist(),
        ),
    )
