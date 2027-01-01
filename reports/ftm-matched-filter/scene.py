"""Read a scene that `cut_scenes.py` wrote."""

from pathlib import Path

import numpy as np
import xarray as xr


SCENES = Path(__file__).resolve().parent / "scenes"


def read_scene(name, low=0.0, high=np.inf, folder=SCENES):
    """A scene between two wavelengths, nm: the dataset with `radiance` (row, column,
    band) in mW m-2 nm-1 sr-1 and its `noise` at the scene's middle brightness."""
    with xr.open_dataset(Path(folder) / f"{name}.nc") as f:
        inside = (f.wavelength > low) & (f.wavelength < high)
        data = f.isel(band=np.flatnonzero(inside)).load()
    light = data.counts.astype(float) * data.step + data.start
    data["radiance"] = light.transpose("row", "column", "band")
    middle = data.radiance.median(("row", "column"))
    data["noise"] = np.sqrt(data.noise_start + data.noise_slope * middle)
    return data.drop_vars("counts")
