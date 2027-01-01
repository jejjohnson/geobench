"""Let each trained network read its fields: `python read_fields.py field_0 ...`."""

import sys

import numpy as np
from fields import HERE, Field
from finder import CONFIG as FINDER, HILL, PAD, TANKS, finds, read, restore
from fit_nets import CONFIG as NETS
from scipy.special import expit

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def piece(name):
    """The rows and columns of a field that no network has learned from, as (top, left,
    bottom, right): all blocks for test and practice of the Delaware field, and the
    others a strip without the blocks that `blocks` of a recipe takes."""
    c, side = FINDER["block"], Field(name).side
    if name == "delaware":
        rows, columns = np.array(FINDER["test"] + FINDER["practice"]).T
        return (
            rows.min() * c,
            columns.min() * c,
            (rows.max() + 1) * c,
            (columns.max() + 1) * c,
        )
    first, last = CONFIG["columns"]
    return 0, first * c, side, last * c


def read_one(net, name):
    """Finds of one network in one field, in the field's own pixels, with what it says
    about each; and the maps themselves for the Delaware field."""
    field, (top, left, bottom, right) = Field(name), piece(name)
    bands = [field.seen, field.radar] if 7 in net.uses else [field.seen]
    maps = read(net, np.concatenate([b[:, top:bottom, left:right] for b in bands]))
    boxes, scores = finds(maps)
    out = dict(
        boxes=np.add(boxes, [top, left, top, left]).astype("float32"),
        scores=scores.astype("float32"),
    )
    if name == "delaware":
        whole = lambda z: np.round(255 * expit(z)).astype("uint8")
        out |= dict(
            hill=whole(maps[HILL]),
            pad=whole(maps[PAD]),
            tanks=maps[TANKS].astype("float16"),
        )
    return out


if __name__ == "__main__":
    (HERE / "maps").mkdir(exist_ok=True)
    for name in sys.argv[1:] or CONFIG["reads"]:
        wide = bool(NETS["nets"][name].get("radar"))
        net = restore(name, (0, 1, 2, 3, 4, 5, 6, 7) if wide else (0, 1, 2, 3, 4, 5))
        for where in CONFIG["reads"][name]:
            out = read_one(net, where)
            np.savez_compressed(HERE / f"maps/{name}-{where}.npz", **out)
            print(name, where, len(out["boxes"]), flush=True)
