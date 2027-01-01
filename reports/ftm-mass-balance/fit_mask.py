"""The numbers of 19.1: what a mask keeps of the gas and what it takes from the
ground."""

import json

import numpy as np
from balance import (
    CONFIG as USUAL,
    HERE,
    SOURCE,
    Ground,
    Plumes,
    distance,
    draw_mask,
    published_mask,
    save,
)
from scipy.ndimage import gaussian_filter

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def station(ground, plumes):
    """The gas and the reading of the picture that the chapter keeps coming back to."""
    one = CONFIG["station"]
    gas = one["rate"] * plumes.shown["station"][one["plume"]]
    rng = np.random.default_rng(one["seed"])
    return gas, ground.read(gas) + ground.piece(rng, gas.shape)


def by_recipe(reading, ground, line, blur, grow, touch):
    """The mask of one of the recipes."""
    near = SOURCE if touch else None
    least = None if touch else 1
    return draw_mask(reading, ground, line, blur, grow, near, least)


def circles(ground, gas, reading):
    """All the mass in growing circles around the leak, with no mask at all, and how
    far the ground alone is from zero there."""
    way = distance(gas.shape, SOURCE, ground.size)[0]
    radii = np.linspace(*CONFIG["circles"][:2], CONFIG["circles"][2])
    inside = [way <= r for r in radii]
    rng = np.random.default_rng(CONFIG["station"]["seed"])
    empty = [ground.piece(rng, gas.shape) for _ in range(CONFIG["clean"])]
    sums = np.array([[e[i].sum() for i in inside] for e in empty]) * ground.kg
    pixels = np.array([i.sum() for i in inside])
    return dict(
        radius=radii.tolist(),
        true=[float(gas[i].sum() * ground.kg) for i in inside],
        read=[float(reading[i].sum() * ground.kg) for i in inside],
        off=sums.std(0).tolist(),
        mean=sums.mean(0).tolist(),
        independent=(ground.noise * ground.kg * np.sqrt(pixels)).tolist(),
        pixels=pixels.tolist(),
    )


def balance(ground, plumes, rates, lines, recipe):
    """For each leak and each line: what share of the gas the mask holds, what the
    ground adds to it, as a share of the gas, and how much the sum varies."""
    rng = np.random.default_rng(CONFIG["station"]["seed"])
    some = plumes.shown["station"]
    empty = [ground.piece(rng, some[0].shape) for _ in some]
    allowed = distance(some[0].shape, SOURCE, ground.size)[0] <= CONFIG["within"]
    kept, added = (np.zeros((len(rates), len(lines), len(some))) for _ in range(2))
    for r, rate in enumerate(rates):
        for k, (one, floor) in enumerate(zip(some, empty, strict=True)):
            read = ground.read(rate * one)
            total = (rate * one)[allowed].sum()
            for j, line in enumerate(lines):
                mask = by_recipe(read + floor, ground, line, **recipe) & allowed
                kept[r, j, k] = read[mask].sum() / total
                added[r, j, k] = floor[mask].sum() / total
    both = kept + added
    return dict(
        kept=kept.mean(-1).tolist(),
        added=added.mean(-1).tolist(),
        both=both.mean(-1).tolist(),
        spread=both.std(-1).tolist(),
    )


def published(ground):
    """Our mass inside the published outlines and circles, beside the published one."""
    out = []
    for p in json.loads((HERE / "fits/published.json").read_text()):
        mask = published_mask(ground, p)
        out.append(
            dict(
                name=p["name"],
                ours=ground.mass(mask),
                theirs=p["mass"],
                pixels=int(mask.sum()),
                offset=float(mask.sum() * CONFIG["offset"] * ground.kg),
            )
        )
    return out


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    gas, reading = station(ground, plumes)
    rows = slice(*CONFIG["station"]["rows"])
    lines = np.linspace(*CONFIG["lines"][:2], CONFIG["lines"][2])
    sizes = np.geomspace(*CONFIG["sizes"][:2], CONFIG["sizes"][2])
    way = distance(gas.shape, SOURCE, ground.size)[0] <= CONFIG["within"]
    mask = draw_mask(reading, ground)
    save(
        "mask",
        dict(
            station=dict(
                gas=gas[rows].tolist(),
                reading=reading[rows].tolist(),
                soft=gaussian_filter(reading, USUAL["blur"])[rows].tolist(),
                source=[SOURCE[0] - rows.start, SOURCE[1]],
                rate=CONFIG["station"]["rate"],
                total=float(gas[way].sum() * ground.kg),
                mass=float(reading[mask].sum() * ground.kg),
                true=float(gas[mask].sum() * ground.kg),
                pixels=int(mask.sum()),
                most=float(reading.max()),
            ),
            noise=ground.noise,
            soft=ground.soft[USUAL["blur"]],
            kg=ground.kg,
            size=ground.size,
            unit=ground.unit,
            circles=circles(ground, gas, reading),
            lines=lines.tolist(),
            rates=list(CONFIG["rates"]),
            recipes={
                n: balance(ground, plumes, CONFIG["rates"], lines, recipe)
                for n, recipe in CONFIG["recipes"].items()
            },
            sizes=dict(rates=sizes.tolist())
            | balance(
                ground,
                plumes,
                sizes,
                [USUAL["line"]],
                CONFIG["recipes"]["blurred"] | {"blur": USUAL["blur"]},
            ),
            published=published(ground),
        ),
    )
