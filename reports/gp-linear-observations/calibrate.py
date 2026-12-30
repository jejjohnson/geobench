"""What the pixels and the edge are worth, from days that are not the one we score.

    pixi run dvc repro reports/gp-linear-observations/dvc.yaml:calibrate

The infrared, averaged with the footprint of a pixel, is what the pixel should have said. What is left is the
pixel's error. Its covariance, by distance, gives the size and the width of the error that neighbours share.

The infrared next to the ice says how far the water there is from its freezing point: `edge_sd` is the typical
distance, as a standard deviation that a few warm readings cannot spoil. For each day that we score, that day is left out here. The clear sky that hides from the model stays hidden.
"""

import numpy as np
import pandas as pd
from model import BEAM, FREEZING, HERE, Day, apart, tables, to_lonlat
from scipy.optimize import minimize

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WIDE_BOX = CONFIG["wide_box"]
SCORED = CONFIG[
    "scored"
]  # the days with an edge, pixels and a clear sky near each other
BINS = np.array(CONFIG["bins"])  # km; the pixels are 17 to 28 km apart
CLEAR = CONFIG["clear"]  # the part of the footprint that the infrared must cover
CELL_KM2 = CONFIG["cell_km2"]  # one infrared cell, 0.1° x 0.1°, on the equator
CLEAR_FOR = CONFIG[
    "clear_for"
]  # km: the widest footprint that the comparison of blurs has to cover
FEWEST = CONFIG["fewest"]  # pixels a day
AT_ICE = CONFIG["at_ice"]  # km


def footprint(d, area, beam=BEAM):
    """The weight of every infrared cell in every pixel: one, summed over a pixel with a clear sky."""
    return (
        np.where(d < 3.5 * max(beam, 10.0), np.exp(-(d**2) / 2 / beam**2), 0)
        * area
        / (2 * np.pi * beam**2)
    )


def error_of_pixels(day, clear_for=BEAM):
    """The pixels with a clear sky, their error, their distance to the infrared (N, M) and its cells' areas."""
    d, area = apart(day.x, day.s), CELL_KM2 * np.cos(np.radians(to_lonlat(day.s)[:, 1]))
    clear = footprint(d, area, clear_for).sum(1) > CLEAR
    w = footprint(d[clear], area)
    return clear, day.y[clear] - w @ day.t / w.sum(1), d[clear], area


def covariance_by_distance(day):
    clear, left, _, _ = error_of_pixels(day)
    if len(left) < FEWEST:
        return None
    left = left - left.mean()
    far, pairs = apart(day.x[clear], day.x[clear]), np.outer(left, left)
    bin_ = np.digitize(far, BINS) - 1
    return [
        [far[bin_ == k].mean(), pairs[bin_ == k].mean()] for k in range(len(BINS) - 1)
    ]


def shared(rows):
    """Size, width and the noise that is left, from the median covariance over days."""
    middle, seen = np.median(rows, 0).T

    def loss(p):
        size, wide, noise = np.exp(p)
        return (
            (
                (
                    size**2 * matern(middle, wide)
                    + np.r_[noise**2, np.zeros(len(middle) - 1)]
                )
                - seen
            )
            ** 2
        ).sum()

    return (
        np.exp(
            minimize(
                loss,
                np.log([0.24, 30, 0.1]),
                method="Nelder-Mead",
                options=dict(maxiter=2000, xatol=1e-5, fatol=1e-12),
            ).x
        ),
        middle,
        seen,
    )


if __name__ == "__main__":
    all_tables = tables()
    days = {
        d: Day(all_tables, d, WIDE_BOX)
        for d in range(1, 32)
        if (all_tables["pixels"]["day"] == d).any()
    }
    rows = {
        d: row
        for d, day in days.items()
        if (row := covariance_by_distance(day)) is not None
    }
    at_ice = {d: day.t[day.to_ice < AT_ICE] for d, day in days.items()}
    out, curves = [], []
    for scored in SCORED:
        (size, wide, noise), middle, seen = shared(
            [row for d, row in rows.items() if d != scored]
        )
        water = np.concatenate([t for d, t in at_ice.items() if d != scored])
        out.append(
            dict(
                day=scored,
                size=size,
                width_km=wide,
                noise=noise,
                days=len(rows) - (scored in rows),
                ice_water_low=np.quantile(water, 0.1),
                ice_water_c=np.median(water),
                ice_water_high=np.quantile(water, 0.9),
                edge_sd=1.4826 * np.median(np.abs(water - FREEZING)),
            )
        )
        curves.append(pd.DataFrame(dict(day=scored, km=middle, covariance=seen)))
    pd.DataFrame(out).round(4).to_csv(HERE / "fits/shared.csv", index=False)
    pd.concat(curves).round(5).to_csv(HERE / "fits/shared_by_distance.csv", index=False)

    # which blur of the infrared looks most like the pixels? The same pixels for every width.
    found = []
    for d in SCORED:
        clear, _, apart_km, area = error_of_pixels(days[d], CLEAR_FOR / 2.35482)
        near = apart_km.min(0) < 3.5 * 100 / 2.35482
        for full in np.arange(5, 101, 5):
            w = footprint(apart_km[:, near], area[near], full / 2.35482)
            left = days[d].y[clear] - w @ days[d].t[near] / w.sum(1)
            found.append(
                dict(day=d, footprint_km=full, pixels=len(left), spread=np.std(left))
            )
    pd.DataFrame(found).round(4).to_csv(HERE / "fits/blur.csv", index=False)
    print(pd.read_csv(HERE / "fits/shared.csv").to_string())
    print(
        pd.read_csv(HERE / "fits/blur.csv")
        .pivot(index="footprint_km", columns="day", values="spread")
        .to_string()
    )
