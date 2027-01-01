"""Cut twelve other deserts out of Tanager-1's open pictures. Not a stage.

A file holds 500 MB and we need a tenth of it, so only the blocks of bytes with the
channels of the window in three strips of the scene are read."""

import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
SWATH = "HDFEOS/SWATHS/HYP"


class Remote(io.RawIOBase):
    """A file on a server, read in blocks as they are needed."""

    def __init__(self, url):
        self.url, self.place, self.blocks = url, 0, {}
        ask = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(ask, timeout=60) as answer:
            self.size = int(answer.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, offset, whence=0):
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def block(self, number):
        if number not in self.blocks:
            first = number * CONFIG["block"]
            last = min(first + CONFIG["block"], self.size) - 1
            ask = urllib.request.Request(
                self.url, headers={"Range": f"bytes={first}-{last}"}
            )
            with urllib.request.urlopen(ask, timeout=120) as answer:
                self.blocks[number] = answer.read()
        return self.blocks[number]

    def readinto(self, buffer):
        number, start = divmod(self.place, CONFIG["block"])
        some = self.block(number)[start : start + len(buffer)]
        buffer[: len(some)] = some
        self.place += len(some)
        return len(some)


def cut(name, scene):
    """Write `archive/<name>.npz`."""
    url = f"{CONFIG['host']}/{scene['id']}_basic_radiance_hdf5.h5"
    with h5py.File(io.BufferedReader(Remote(url), CONFIG["block"])) as f:
        fields, places = f[f"{SWATH}/Data Fields"], f[f"{SWATH}/Geolocation Fields"]
        light = fields["toa_radiance"]
        nm = light.attrs["wavelengths"]
        bands = np.flatnonzero((nm > CONFIG["window"][0]) & (nm < CONFIG["window"][1]))
        rows, high = light.shape[1], light.chunks[1]  # a strip is a row of chunks
        whole = rows // high
        strips = [
            slice(k * high, (k + 1) * high) for k in (1, whole // 3 + 1, 2 * whole // 3)
        ]
        read = lambda field: np.concatenate([field[r] for r in strips])
        values = np.concatenate(
            [light[bands[0] : bands[-1] + 1, r] for r in strips], axis=1
        )
        middle = rows // 2, light.shape[2] // 2
        about = dict(
            nm=nm[bands],
            rows=np.concatenate([np.arange(r.start, r.stop) for r in strips]),
            cloud=read(fields["beta_cloud_mask"]).astype("uint8"),
            sun=fields["sun_zenith"][middle],
            view=fields["sensor_zenith"][middle],
            at=(places["Latitude"][middle], places["Longitude"][middle]),
        )
    step = CONFIG["noise"] / CONFIG["steps"]
    if not (values > -999).all():
        raise ValueError(f"{name} has pixels without data")
    counts = np.clip(np.round(np.moveaxis(values, 0, -1) / step), 0, 65535)
    about["cloud"][(counts == 65535).any(-1)] = 1  # a glint, too bright to be saved
    (HERE / "archive").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / f"archive/{name}.npz", counts=counts.astype("uint16"), step=step, **about
    )
    print(name, counts.shape, f"brightest {values.max():.1f}", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor() as pool:
        list(pool.map(cut, *zip(*CONFIG["scenes"].items(), strict=True)))
