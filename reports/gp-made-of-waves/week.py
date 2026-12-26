"""The map of the week from all readings and 8,704 fixed waves: `fits/week.npz`.

Mean and standard deviation (without the noise) in hPa every four hours, on a grid of 1° in latitude and 1.5° in
longitude, from the north-west corner.
"""

import numpy as np
from fit import HALF_WIDTHS, MODES
from model import CENTRE, HERE, Fixed, Weights, density, flat, readings, settings


LAT, LON, HOUR = np.arange(59.5, 22, -1.0), np.arange(-179.25, -120, 1.5), np.arange(0, 192, 4.0)


if __name__ == "__main__":
    where, hpa, _ = readings()
    theta, waves = settings("fixed_large"), Fixed(HALF_WIDTHS, MODES["fixed_large"])
    G, b, yy, N = waves.pass_over(where, hpa - hpa.mean())
    root = np.sqrt(density(theta, waves.w))
    solved = Weights(G * root[:, None] * root, b * root, yy, N, theta["noise"])
    lat, lon = (part.ravel() for part in np.meshgrid(LAT, LON, indexing="ij"))
    maps = [solved.map(waves(theta, np.stack([*flat(lat, lon), np.full(lat.size, t - CENTRE)], axis=1))) for t in HOUR]
    shape = (len(HOUR), len(LAT), len(LON))
    mean = np.reshape([m for m, _ in maps], shape) + hpa.mean()
    sd = np.sqrt(np.reshape([v for _, v in maps], shape))
    np.savez_compressed(HERE / "fits/week.npz", mean=mean.astype(np.float32), sd=sd.astype(np.float32))
    print("pressure", mean.min().round(1), mean.max().round(1), "error bar", sd.min().round(2), np.median(sd).round(2), sd.max().round(2))
