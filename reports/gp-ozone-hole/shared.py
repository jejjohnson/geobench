"""How far the pixels of one orbit share their error, from the places that two orbits saw one after the other.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:shared

The next orbit comes 100 minutes later. Where it sees the same place, the ozone field drops out of the difference, and
what is left is the error of the model: the air that moved, the angle of view, the small detail. The correlation of
the difference with itself a distance away says how far it is shared. The squares of the figures' maps are used, with
at least 20 readings of each orbit.
"""

import json

import numpy as np
from model import CELL, HERE, ORBITS, SIDE, raster, read_day

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FEWEST, FURTHEST = CONFIG["fewest"], CONFIG["furthest"]


def orbit_maps(day):
    maps = []
    for orbit in range(ORBITS):
        rows = day.orbit == orbit
        count, mean = raster(day.where[rows], day.ozone[rows])
        maps.append(np.where(count >= FEWEST, mean, np.nan).reshape(SIDE, SIDE))
    return np.array(maps)


def correlation(gaps):
    """The mean product of two squares of the same difference, by their distance, from FFTs of twice the size."""
    wide = (2 * SIDE, 2 * SIDE)
    products, pairs = np.zeros(wide), np.zeros(wide)
    for gap in gaps:
        products += np.fft.ifft2(
            np.abs(np.fft.fft2(np.nan_to_num(gap), s=wide)) ** 2
        ).real
        pairs += np.fft.ifft2(
            np.abs(np.fft.fft2(np.isfinite(gap).astype(float), s=wide)) ** 2
        ).real
    steps = np.fft.fftfreq(2 * SIDE, 1 / (2 * SIDE))
    far = CELL * np.hypot(*np.meshgrid(steps, steps))
    edges = np.arange(CELL / 2, FURTHEST, CELL)
    bins = np.digitize(far, edges)
    each = [
        (products[bins == k].sum() / pairs[bins == k].sum())
        / (products[0, 0] / pairs[0, 0])
        for k in range(1, len(edges))
    ]
    middle = [
        (far[bins == k] * pairs[bins == k]).sum() / pairs[bins == k].sum()
        for k in range(1, len(edges))
    ]
    return np.r_[0, middle], np.r_[1, each]


def shared_reach(far, rho):
    """The distance in km where the correlation has fallen to 1/e."""
    k = int(np.argmax(rho < np.exp(-1)))
    return float(np.interp(-np.exp(-1), -rho[k - 1 : k + 1], far[k - 1 : k + 1]))


def side_of_square(reach):
    """The reach, rounded to 50 km."""
    return float(round(reach / 50) * 50)


if __name__ == "__main__":
    maps = orbit_maps(read_day())
    gaps = maps[1:] - maps[:-1]
    far, rho = correlation(gaps)
    reach = shared_reach(far, rho)
    first_last = maps[-1] - maps[0]
    rms = lambda gap: float(np.sqrt(np.nanmean(gap**2)))
    said = dict(
        far=far.round(1).tolist(), correlation=rho.round(4).tolist(), reach=round(reach, 1), cell=side_of_square(reach),
        next_orbit=dict(rms=rms(gaps), squares=int(np.isfinite(gaps).sum())), first_and_last=dict(rms=rms(first_last), mean=float(np.nanmean(first_last)), squares=int(np.isfinite(first_last).sum())),
        by_pair=[rms(gap) for gap in gaps],
    )  # fmt: skip
    (HERE / "fits/shared.json").write_text(json.dumps(said, indent=1) + "\n")
    np.savez_compressed(HERE / "fits/shared.npz", gaps=gaps.astype("f4"))
    print(json.dumps(said, indent=1))
