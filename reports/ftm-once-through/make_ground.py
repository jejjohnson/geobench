"""Writes `fits/ground.npz`: a real desert in two bands, one that methane darkens and one
beside it."""

import sys

import numpy as np
from chain import HERE, REPORTS

from geobench.tutorials.settings import read_settings


sys.path.append(str(REPORTS / "ftm-matched-filter"))  # chapter 12: the scenes

from scene import read_scene


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    data = read_scene("desert", *CONFIG["scene"])
    nm, light = data.wavelength.values, data.radiance.values
    bands = {}
    for name in ("methane", "beside"):
        low, high = CONFIG[name]
        bands[name] = (nm > low) & (nm < high)
    with np.load(REPORTS / "ftm-mass-balance/fits/desert.npz") as f:
        clean, size = f["clean"], float(f["size"])
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/ground.npz",
        clean=clean,
        size=size,
        nm=nm[bands["methane"]],
        width=data.width.values[bands["methane"]],
        near=nm[bands["beside"]],
        wide=data.width.values[bands["beside"]],
        angles=[float(data[f"{of}_zenith"].median()) for of in ("sun", "sensor")],
        noise=[
            # of the mean of a band, from the channels' own noise
            float(np.sqrt((data.noise.values[b] ** 2).sum()) / b.sum())
            for b in bands.values()
        ],
        **{name: light[..., b].mean(-1).astype("float32") for name, b in bands.items()},
    )
