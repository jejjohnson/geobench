"""Who could have made this reading? One run backwards for a few single readings. Writes
`fits/footprints.npz`."""

import numpy as np
from window import Year
from world import HERE, MONTHS, box_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def main():
    year = Year()
    e = np.load(HERE / "fits/eyes.npz")
    jobs = [*CONFIG["flasks"], *CONFIG["looks"]]
    sat, ground = (np.zeros((len(jobs), n)) for n in (len(year.keys), len(year.month)))
    for n, (site, month) in enumerate(CONFIG["flasks"].items()):
        ground[n] = (e["flask_site"] == site) & (e["flask_month"] == month)
    for n, (lat, lon, month) in enumerate(
        CONFIG["looks"].values(), len(CONFIG["flasks"])
    ):
        row, place = box_of(lat, lon)
        sat[n] = year.keys == month * 3312 + row * 72 + place
    if not ((sat.sum(1) + ground.sum(1)) == 1).all():
        raise ValueError("every job needs exactly one reading")
    last = max([*CONFIG["flasks"].values(), *(v[2] for v in CONFIG["looks"].values())])
    slopes = year.back(sat, ground, int(np.flatnonzero(last == MONTHS)[-1]))
    np.savez_compressed(HERE / "fits/footprints.npz", names=jobs, slopes=slopes)


if __name__ == "__main__":
    main()
