"""Ask every detector of the chapter for the same leaks: `python fit_trials.py <run>`.

16.2 to 16.4 read what this writes."""

import json
import sys

import numpy as np
from fit_nets import CONFIG as NETS
from grounds import HERE, HUNT, look
from hunt import RATES, Scene, finds
from net import read, restore
from published import as_shape, shapes
from scipy.ndimage import gaussian_filter
from trials import ask, half, layouts, upside_down

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def fat(pictures, bands, weight=CONFIG["weight"]):
    """The filter of 13.6 for a t law: a strange pixel counts less."""
    far = bands * np.exp(pictures[1])
    return np.maximum(pictures[0], 0) * np.sqrt((weight - 1) / (weight - 2 + far))


def network(name):
    """A network's map. The logit is stretched so that it's above zero, as the judge
    wants it: the order of the pixels stays."""
    uses = (NETS["usual"] | NETS["nets"][name])["uses"]
    detector = restore(name, uses)
    return lambda pictures, ln: np.exp(read(detector, pictures).astype(float) / 4)


def detectors(scene, nets):
    return {
        "filter": lambda pictures, ln: np.maximum(pictures[0], 0),
        "t law": lambda pictures, ln: fat(pictures, scene.bands),
        "t law, blurred": lambda pictures, ln: gaussian_filter(
            fat(pictures, scene.bands), CONFIG["blur"]
        ),
    } | {n: network(n) for n in nets}


def logit(map_value):
    return float(4 * np.log(map_value))


if __name__ == "__main__":
    name = sys.argv[1]
    run = CONFIG["runs"][name]
    s = Scene(run["scene"])
    shape = run["shape"]
    if shape == "published":
        shape = as_shape(shapes(CONFIG["shapes"]), s, HUNT["leaks"]["wind"])
    put = layouts(s, shape, run["layouts"])
    ways = detectors(s, run["nets"])
    rates = RATES[: CONFIG["rates"]]
    got = ask(s, ways, put, CONFIG["falses"], rates)
    empty = look(s.ln, s)[0]
    under = upside_down(empty)
    out = {}
    for n, way in ways.items():
        net = n in run["nets"]
        map_, flipped = way(empty, s.ln), way(under, s.ln)
        grid = np.linspace(*CONFIG["lines"]["net" if net else "filter"])
        at = np.exp(grid / 4) if net else grid
        out[n] = dict(
            lines=grid.tolist(),
            counts=[int(finds(map_, z, s.clean)[1]) for z in at],
            under=[int(finds(flipped, z, s.clean)[1]) for z in at],
            falses={
                str(f): half(v["hits"], rates)
                | dict(
                    line=logit(v["line"]) if net else v["line"],
                    hits=["".join(str(int(h)) for h in row) for row in v["hits"]],
                )
                for f, v in got[n].items()
            },
        )
        print(
            name,
            n,
            {f: v["half"] and round(v["half"]) for f, v in out[n]["falses"].items()},
            flush=True,
        )
    leaks = [
        dict(
            layout=i,
            bright=float(empty[2][on].mean()),
            strange=float(np.median(empty[1][on])),
            pixels=int(on.sum()),
            at=np.argwhere(on).mean(0).round(1).tolist(),
        )
        for i, one in enumerate(put)
        for k in range(one.count)
        for on in [one.names == k + 1]
    ]
    (HERE / "fits").mkdir(exist_ok=True)
    values = dict(rates=rates.tolist(), square=s.square, leaks=leaks, ways=out)
    (HERE / f"fits/trials_{name}.json").write_text(json.dumps(values, allow_nan=False))
