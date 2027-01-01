"""The tiles of `fetch_tiles.py` for METER-ML's test places, whose kinds experts checked
on sharp pictures, in `checked.npz`."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from archives import squares
from fetch_tiles import CONFIG as TILES, FIELDS, HERE, inside, places, scene_over

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def cut(where, half):
    """The tiles of the places of one cell of a degree, and which places they are."""
    left, out = np.arange(len(where)), []
    while len(left):
        scene = scene_over(where[left[0]])
        if scene is None:
            left = left[1:]
            continue
        xy, ok = inside(scene, where[left], half)
        if not ok.any():
            left = left[1:]
            continue
        corners = 10 * np.round((xy[ok] + [-half, half]) / 10)
        out.append(
            (
                squares(scene["folder"], FIELDS["bands"], corners, TILES["pixels"]),
                left[ok],
            )
        )
        left = left[~ok][0 if ok[0] else 1 :]
    return out


if __name__ == "__main__":
    where, kind = places(CONFIG["places"])
    cells = np.floor(where).astype(int)
    names, cell = np.unique(cells, axis=0, return_inverse=True)
    groups = [np.flatnonzero(cell.ravel() == k) for k in range(len(names))]
    half = 5 * TILES["pixels"]
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        got = list(
            pool.map(lambda at: [(x, at[k]) for x, k in cut(where[at], half)], groups)
        )
    light, at = (
        np.concatenate(part) for part in zip(*[q for g in got for q in g], strict=True)
    )
    good = (light > 0).all((1, 2, 3))
    np.savez_compressed(
        HERE / "checked.npz",
        light=light[good],
        kind=kind[at][good].astype("U8"),
        place=where[at][good],
    )
    print(
        len(where),
        len(groups),
        light.shape,
        good.mean(),
        np.unique(kind[at][good], return_counts=True),
    )
