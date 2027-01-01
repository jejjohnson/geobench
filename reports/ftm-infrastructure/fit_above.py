"""The numbers of 22.1: how large sites are, and what light they send back."""

import json

import numpy as np
import shapely
from fields import CONFIG as FIELDS, FETCH, HERE, Field

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
METRE = FIELDS["unit"]


def spread(sides):
    """How many, and the sizes (m) that 10, 50 and 90 % of them stay below."""
    return dict(count=len(sides), sides=np.percentile(sides, [10, 50, 90]).tolist())


def light(field, rng):
    """The median reflectance in each band of pads without a tank, of pixels with a
    tank's middle, and of the ground that no outline touches."""
    pads = field.drawn(field.pads)
    near = field.drawn(shapely.buffer(field.shapes, CONFIG["clear"]), touched=True)
    at = np.floor(field.tanks).astype(int)
    at = at[((at >= 0) & (at < field.side)).all(1)]
    tank = np.zeros_like(pads)
    tank[tuple(at.T)] = True
    out = {}
    for name, where in dict(pad=pads & ~tank, tank=tank & pads, ground=~near).items():
        spots = np.argwhere(where)
        if len(spots) < CONFIG["least"]:
            continue
        spots = rng.permutation(spots)[: CONFIG["pixels"]]
        some = field.light[:, *spots.T] / 1e4
        out[name] = np.median(some, 1).tolist()
    return out


if __name__ == "__main__":
    rng, sizes, lights = np.random.default_rng(CONFIG["seed"]), {}, {}
    for name, place in FETCH["fields"].items():
        field = Field(name)
        area = shapely.area(field.shapes) * METRE**2
        for kind in ("tank", "quarry", "landfill"):
            # some are on the map as a point, without a size
            sizes.setdefault(kind, []).append(area[(field.kind == kind) & (area > 0)])
        sizes.setdefault("pad", []).append(area[field.is_pad])
        lights[name] = dict(where=place["where"], **light(field, rng))
    sizes = {k: np.concatenate(v) for k, v in sizes.items()}
    # a tank is a disc, and the others are about square
    sides = {
        k: np.sqrt(v * (4 / np.pi if k == "tank" else 1)) for k, v in sizes.items()
    }
    out = dict(
        sizes={k: spread(v) for k, v in sides.items()},
        lights=lights,
        bands=FETCH["bands"],
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/above.json").write_text(json.dumps(out))
    print(out["sizes"])
    for name, one in lights.items():
        print(
            name, {k: np.round(v, 3).tolist() for k, v in one.items() if k != "where"}
        )
