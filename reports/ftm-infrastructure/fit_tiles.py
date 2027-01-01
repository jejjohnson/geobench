"""The networks of 22.3, one variant at a time: `python fit_tiles.py all ...`. Each is
trained three times, each time without a third of the scenes, which judge it."""

import sys

import numpy as np
from fields import HERE, looks
from judge_tile import KINDS, chances, teach, tiles

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def checked(place):
    """The places that experts checked, without those near a tile of ours."""
    with np.load(HERE / "checked.npz") as file:
        seen = np.stack([looks(one) for one in file["light"]])
        kind, there = np.array([KINDS.index(k) for k in file["kind"]]), file["place"]
    wide = np.cos(np.radians(there[:, 1]))[:, None]
    east = (there[:, None, 0] - place[None, :, 0]) * wide
    far = np.hypot(east, there[:, None, 1] - place[None, :, 1]).min(1) * 111.32  # km
    keep = far > CONFIG["apart"]
    return seen[keep], kind[keep]


def folds(scene, rng):
    """Which fold each tile is in: all tiles of a scene are in the same one."""
    return rng.permutation(np.arange(scene.max() + 1) % CONFIG["folds"])[scene]


if __name__ == "__main__":
    seen, kind, scene, place = tiles()
    other, truth = checked(place)
    (HERE / "fits/tiles").mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or CONFIG["variants"]:
        v = CONFIG["variants"][name]
        rng = np.random.default_rng(CONFIG["seed"])
        fold = folds(scene, rng)
        mine, theirs = np.zeros((len(kind), len(KINDS))), []
        for k in range(CONFIG["folds"]):
            out = fold == k
            judge = teach(
                seen[~out], kind[~out], CONFIG["seed"] + k, v["bands"], v["rare"]
            )
            mine[out] = chances(judge, seen[out], v["bands"])
            theirs.append(chances(judge, other, v["bands"]))
            print(
                name,
                k,
                (mine[out].argmax(1) == kind[out]).mean().round(3),
                (theirs[-1].argmax(1) == truth).mean().round(3),
                flush=True,
            )
        np.savez_compressed(
            HERE / f"fits/tiles/{name}.npz",
            mine=mine.astype("float32"),
            theirs=np.array(theirs, "float32"),
            truth=truth,
            fold=fold,
        )
