"""The Delaware field in Sentinel-1's radar, on the pixels of Sentinel-2, in
`fields/radar.npz`."""

import numpy as np
import rasterio
from fields import FETCH, HERE, Field
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def warped(url, place):
    """One polarisation of one pass on the pixels of the field: the average of its
    power over each pixel, as the archive has it (no calibration)."""
    side, unit = 100 * place["side"], 10.0
    x, y = place["corner"]
    middle = Transformer.from_crs(place["epsg"], 4326, always_xy=True).transform(
        x + side * unit / 2, y - side * unit / 2
    )
    with rasterio.open(url) as file:
        points, crs = file.gcps
        far = lambda p: max(abs(p.x - middle[0]), abs(p.y - middle[1]))
        near = [p for p in points if far(p) < CONFIG["reach"]]
        rows, columns = ([getattr(p, k) for p in near] for k in ("row", "col"))
        edge = CONFIG["around"]
        top, left = (max(int(min(q)) - edge, 0) for q in (rows, columns))
        window = rasterio.windows.Window(
            left,
            top,
            min(int(max(columns)) + edge, file.width) - left,
            min(int(max(rows)) + edge, file.height) - top,
        )
        power = file.read(1, window=window).astype("float32") ** 2
    for p in near:
        p.row, p.col = p.row - top, p.col - left
    out = np.zeros((side, side), "float32")
    reproject(
        power,
        out,
        gcps=near,
        src_crs=crs,
        dst_transform=from_origin(x, y, unit, unit),
        dst_crs=f"EPSG:{place['epsg']}",
        resampling=Resampling.average,
    )
    return out


def slid(radar, light):
    """How far the radar's picture must move, in whole pixels, until its edges lie on
    those of the other picture."""
    edges = lambda a: np.hypot(*np.gradient(gaussian_filter(a, CONFIG["blur"])))
    even = lambda a: (a - a.mean()) / a.std()
    a, b = (
        even(np.minimum(e, np.percentile(e, CONFIG["cap"])))
        for e in map(edges, (radar, light))
    )
    match = (
        np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape) / a.size
    )
    far = CONFIG["slide"]
    part = np.roll(match, (far, far), (0, 1))[: 2 * far + 1, : 2 * far + 1]
    r, c = np.unravel_index(part.argmax(), part.shape)
    return (r - far, c - far), part.max()


if __name__ == "__main__":
    place, field = FETCH["fields"]["delaware"], Field("delaware")
    light = field.seen[:3].mean(0)
    out = {}
    for name, folder in CONFIG["passes"].items():
        both = [
            warped(f"{CONFIG['archive']}/{folder}/measurement/iw-{p}.tiff", place)
            for p in ("vv", "vh")
        ]
        step, match = slid(np.log(both[0] + 1), light)
        print(
            name,
            step,
            round(float(match), 3),
            [int((b == 0).sum()) for b in both],
            flush=True,
        )
        both = [np.roll(b, step, (0, 1)) for b in both]
        out[name] = np.stack([10 * np.log10(b + 1) for b in both]).astype("float16")
    np.savez_compressed(HERE / "fields/radar.npz", **out)
