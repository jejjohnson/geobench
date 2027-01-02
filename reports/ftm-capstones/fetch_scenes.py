"""Two whole scenes of Tanager-1 in methane's window. Not a stage: `data.dvc` holds what
it wrote."""

import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-advanced-filters"))  # reads parts of a file

from fetch_archive import SWATH, Remote  # noqa: E402


CONFIG = read_settings(__file__)
BLOCK = 2**21  # bytes that are read at once


def cut(name):
    """Write `data/<name>.npz`: the light as whole numbers of a step, and the angles,
    the clouds and the place of each pixel."""
    url = f"{CONFIG['host']}/{CONFIG['scenes'][name]}_basic_radiance_hdf5.h5"
    with h5py.File(io.BufferedReader(Remote(url), BLOCK)) as f:
        fields, places = f[f"{SWATH}/Data Fields"], f[f"{SWATH}/Geolocation Fields"]
        light = fields["toa_radiance"]
        nm = light.attrs["wavelengths"]
        between = lambda w: np.flatnonzero((nm > w[0]) & (nm < w[1]))
        bands, grey = between(CONFIG["window"]), between(CONFIG["grey"])
        values = np.moveaxis(light[bands[0] : bands[-1] + 1], 0, -1)
        counts = np.clip(np.round(values / CONFIG["step"]), 0, 65535)
        np.savez_compressed(
            HERE / f"data/{name}.npz",
            counts=counts.astype("uint16"),
            step=CONFIG["step"],
            nm=nm[bands],
            width=light.attrs["fwhm"][bands],
            grey=light[grey[0] : grey[-1] + 1].mean(0).astype("float32"),
            cloud=fields["beta_cloud_mask"][:].astype("uint8"),
            sun=np.median(fields["sun_zenith"][:]),
            view=np.median(fields["sensor_zenith"][:]),
            latitude=places["Latitude"][:],
            longitude=places["Longitude"][:],
        )
    print(name, counts.shape, f"brightest {values.max():.1f}", flush=True)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with ThreadPoolExecutor() as pool:
        list(pool.map(cut, CONFIG["scenes"]))
