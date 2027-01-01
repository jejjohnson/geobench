"""The pictures of the field guide (22.1), one for each kind of site, in `guide.npz`."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from archives import squares
from fetch_tiles import FIELDS, HERE, inside, scene_over

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def cut(place):
    """A square round a place: its light, and the scene it comes from."""
    scene = scene_over(place["at"])
    half = 5 * CONFIG["pixels"]
    xy, ok = inside(scene, np.array([place["at"]], float), half)
    if not ok.all():
        raise ValueError(f"{place['at']} lies at the edge of {scene['name']}")
    corner = 10 * np.round(np.add(xy, [-half, half]) / 10)
    return squares(scene["folder"], FIELDS["bands"], corner, CONFIG["pixels"])[
        0
    ], scene["name"]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(cut, CONFIG["places"].values()))
    light, names = zip(*got, strict=True)
    np.savez_compressed(
        HERE / "guide.npz",
        light=np.stack(light),
        kind=list(CONFIG["places"]),
        scene=names,
    )
    print(dict(zip(CONFIG["places"], names, strict=True)))
