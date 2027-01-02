"""The numbers of tutorial 1.1: a leak of known size goes through the chain and comes back
as a rate, with one more link of the real world at a time."""

import sys

import numpy as np
from chain import (
    CONFIG as CHAIN,
    PPM_M,
    REPORTS,
    SIZE,
    STATION,
    Ground,
    Light,
    leak,
    outline,
    plume,
    save,
    weigh,
)

from geobench.tutorials.settings import read_settings


sys.path += [str(REPORTS / f"ftm-{name}") for name in ("mass-balance", "near-ground")]

from balance import Plumes
from fit_winds import CONFIG as WINDS, noon


CONFIG = read_settings(__file__)


def likely(ratios):
    """The middle of some ratios, and where 8 of 10 lie. They can be negative."""
    low, middle, high = np.quantile(ratios, [0.1, 0.5, 0.9])
    return dict(half=middle, likely=[low, high])


def era5_over_mast(wind):
    """What ERA5 says over what an airport says, in the hours around noon at which the
    airport has about this wind."""
    d = noon(WINDS["airports"], "airport")
    near = np.abs(d["wind"] / wind - 1) < CONFIG["wind"]["near"]
    return d["era"][near] / d["wind"][near]


def torn_plumes():
    """The plumes of chapter 19, kg/m2 of 1 kg/h, and the wind of each."""
    plumes = Plumes(1.0)
    low, high = CONFIG["wind"]["torn"]
    some = (plumes.wind >= low) & (plumes.wind <= high)
    return plumes.gas[some], plumes.wind[some]


def noises(light, ground):
    """What blurs the gas, ppm m: the ground at the end, the ground after the division
    alone, the camera alone, and the ground if the methane band had to do without
    its neighbour."""
    bright = np.median(light.ground, axis=(1, 2))
    camera = float(np.hypot(*(light.noise / bright)) / light.slope)
    few = 1000 * PPM_M
    alone = -np.log(light.kept(np.array([few]))[0, 0]) / few
    one_band = np.log(light.ground[0][light.clean]).std() / alone
    found = dict(
        ground=ground.noise,
        divided=ground.divided,
        camera=camera,
        one_band=one_band,
    )
    return {k: v / PPM_M for k, v in found.items()}


def weaker(light):
    """How many times less light a little gas takes from the channel beside."""
    first, beside = -np.log(light.kept(np.array([1000 * PPM_M]))[:, 0])
    return first / beside


def links(rate, rng, light, ground, torn, winds):
    """The rate at the end of the chain over the true one, with one more link at a time.
    A picture without a plume in it gives no rate."""
    straight, wind = plume(rate), STATION["wind"]
    whole = (straight.shape[1] - 0.5 - CHAIN["grid"]["source"][1]) * SIZE  # m downwind
    ideal = light.read(light.kept(straight))
    ideal_torn = [light.read(light.kept(gas * rate)) for gas in torn[0]]
    rows = {k: [] for k in ("ground", "mask", "torn", "wind")}
    lost = dict(mask=0, torn=0)
    for _ in range(CONFIG["draws"]):
        bare = ground.reading[ground.piece(rng)]
        rows["ground"].append(leak((ideal + bare).sum() * SIZE**2, whole, wind))
        picture = ideal + bare
        mass, length = weigh(picture, outline(picture, ground))
        if mass > 0:
            rows["mask"].append(leak(mass, length, wind))
        else:
            lost["mask"] += 1
        k = int(rng.integers(len(ideal_torn)))
        picture = ideal_torn[k] + bare
        mass, length = weigh(picture, outline(picture, ground))
        if mass > 0:
            rows["torn"].append(leak(mass, length, torn[1][k]))
            rows["wind"].append(rows["torn"][-1] * rng.choice(winds))
        else:
            lost["torn"] += 1
    made = {k: likely(np.array(v) / rate) for k, v in rows.items()}
    made["light"] = dict(half=leak(ideal.sum() * SIZE**2, whole, wind) / rate)
    made["all"] = dict(half=leak(straight.sum() * SIZE**2, whole, wind) / rate)
    return dict(
        rate=rate, rows=made, lost={k: v / CONFIG["draws"] for k, v in lost.items()}
    )


def one_pass(rng, light, ground):
    """The station's leak through every link, with what each step holds on the way."""
    gas = plume()
    for _ in range(CONFIG["shown"]["ground"]):
        box = ground.piece(rng)
    kept = light.kept(gas)
    picture = light.read(kept) + ground.reading[box]
    steps = []
    for line in CONFIG["lines"]:
        mask = outline(picture, ground, line)
        mass, length = weigh(picture, mask)
        found = mask.any()
        steps.append(
            dict(
                line=line,
                mask="".join(map(str, mask.astype(int).ravel())),
                mass=mass,
                length=length if found else None,
                rate=leak(mass, length, STATION["wind"]) if found else None,
            )
        )
    return dict(
        gas=gas / PPM_M,
        reading=picture / PPM_M,
        light=light.ground[:, box[0], box[1]] * kept,
        bare=light.ground[:, box[0], box[1]],
        steps=steps,
    )


if __name__ == "__main__":
    light = Light()
    ground = Ground(light)
    torn, winds = torn_plumes(), era5_over_mast(STATION["wind"])
    rng = np.random.default_rng(CONFIG["seed"])
    gas = np.array(CONFIG["curve"])
    kept = light.kept(gas * PPM_M)
    shown = one_pass(rng, light, ground)
    save(
        "chain",
        dict(
            unit=PPM_M,
            path=light.path,
            noise=noises(light, ground),
            winds=dict(count=len(winds), **likely(winds)),
            torn=len(torn[0]),
            weaker=weaker(light),
            curve=dict(gas=gas, kept=kept, read=light.read(kept) / PPM_M),
            rates=[
                links(rate, rng, light, ground, torn, winds) for rate in CONFIG["rates"]
            ],
            shown=shown,
        ),
    )
