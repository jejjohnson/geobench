"""The maps that the figures of several pages show: three leaks at every size, and a
piece of desert with many leaks in it."""

import numpy as np
from worlds import CONFIG as RULE
from worlds import RATES, World, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def box_of(on, side):
    """A square around the middle of some pixels, inside the map."""
    corner = [
        int(np.clip(v - side / 2, 0, n - side))
        for v, n in zip(np.argwhere(on).mean(0), on.shape, strict=True)
    ]
    return tuple(slice(a, a + side) for a in corner)


if __name__ == "__main__":
    c, world = CONFIG, World("desert")
    short = lambda a: np.asarray(a, float).round(2).tolist()
    out = dict(rates=RATES.tolist(), leaks={n: [] for n in c["leaks"]}, field={})
    boxes, f = {}, c["field"]
    for i, k, maps, gas, names in world.leaks("test"):
        seen = np.where(world.clean, maps[0], 0)
        for name, (layout, leak) in c["leaks"].items():
            if i == layout:
                mine = np.where(names == leak, gas, 0)
                # one box for all sizes, that of the smallest leak's place
                box = boxes.setdefault(name, box_of(names == leak, c["side"]))
                out["leaks"][name].append(dict(map=short(seen[box]), gas=short(mine[box])))
        if i == f["layout"] and k in f["rates"]:
            box = slice(*f["rows"]), slice(*f["columns"])
            truth = np.where((gas > RULE["seen"]) & world.clean, names, 0)
            out["field"][k] = dict(map=short(seen[box]), truth=truth[box].tolist())
    out["field"]["light"] = world.light[slice(*f["rows"]), slice(*f["columns"])].round(3).tolist()
    save("shown", out)
