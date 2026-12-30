"""The map of the week from all readings and 8,704 fixed waves: `fits/week.npz`.

Mean and standard deviation (without the noise) in hPa every four hours, on a grid of 1° in latitude and 1.5° in
longitude, from the north-west corner.
"""

import numpy as np
from fit import HALF_WIDTHS, MODES
from model import CENTRE, HERE, Fixed, Weights, flat, readings, settings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LAT, LON, HOUR = (
    np.arange(*CONFIG["lat"]),
    np.arange(*CONFIG["lon"]),
    np.arange(*CONFIG["hour"]),
)


if __name__ == "__main__":
    where, hpa, _ = readings()
    theta, waves = settings("fixed_large"), Fixed(HALF_WIDTHS, MODES["fixed_large"])
    solved = Weights(
        *waves.with_settings(theta, waves.pass_over(where, hpa - hpa.mean())),
        theta["noise"],
    )
    lat, lon = (part.ravel() for part in np.meshgrid(LAT, LON, indexing="ij"))
    maps = [
        solved.map(
            waves(
                theta,
                np.stack([*flat(lat, lon), np.full(lat.size, t - CENTRE)], axis=1),
            )
        )
        for t in HOUR
    ]
    shape = (len(HOUR), len(LAT), len(LON))
    mean = np.reshape([m for m, _ in maps], shape) + hpa.mean()
    sd = np.sqrt(np.reshape([v for _, v in maps], shape))
    np.savez_compressed(
        HERE / "fits/week.npz", mean=mean.astype(np.float32), sd=sd.astype(np.float32)
    )
    print(
        "pressure",
        mean.min().round(1),
        mean.max().round(1),
        "error bar",
        sd.min().round(2),
        np.median(sd).round(2),
        sd.max().round(2),
    )
