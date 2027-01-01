"""Cut the scenes that chapters 11 to 16 of the methane series share out of Tanager-1's
open pictures, and work out the noise of every channel. Not a stage."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
SWATH = "HDFEOS/SWATHS/HYP"
ANGLES = ("sun_zenith", "sun_azimuth", "sensor_zenith", "sensor_azimuth")


def noise(light):
    """The noise of each channel as sqrt(a + b x), x its radiance: what is left of a
    pixel after its two neighbours in colour and the one before it in the same column
    have said what they can (Roger and Arnold, 1996)."""
    rows, columns, bands = light.shape
    out = np.zeros((bands, 2))
    for b in range(bands):
        sides = [c for c in (b - 1, b + 1) if 0 <= c < bands]
        x = [light[1:, :, c] for c in sides] + [light[:-1, :, b]]
        # a column has a level of its own: the stripes aren't noise
        x = np.stack([v - v.mean(axis=0) for v in x], -1).reshape(-1, len(x))
        y = light[1:, :, b]
        level = y.ravel()
        y = (y - y.mean(axis=0)).ravel()
        weights = np.linalg.lstsq(x, y, rcond=None)[0]
        # the neighbours bring noise of their own, about as much each
        left = (y - x @ weights) / np.sqrt(1 + weights @ weights)
        order = np.array_split(np.argsort(level), CONFIG["bins"])
        at = np.array([level[i].mean() for i in order])
        # the spread by the middle of the bin's sizes: a field's edge isn't noise
        spread = np.array([(np.median(np.abs(left[i])) * 1.4826) ** 2 for i in order])
        slope, start = np.polyfit(at, spread, 1)
        if slope < 0 or start < 0:  # one of the two is lost: keep the other
            slope = max(np.sum(at * spread) / np.sum(at * at), 0) if start < 0 else 0
            start = 0 if start < 0 else spread.mean()
        out[b] = start, slope
    return out


def cut(name, scene):
    """Write `scenes/<name>.nc`."""
    raw = HERE / "raw" / f"{scene['id']}.h5"
    if not raw.exists():
        raw.parent.mkdir(exist_ok=True)
        file = f"basic_radiance_hdf5/{scene['id']}_basic_radiance_hdf5.h5"
        raw.write_bytes(download(f"{CONFIG['host']}/{file}"))
    if hashlib.sha256(raw.read_bytes()).hexdigest() != scene["sha256"]:
        raise ValueError(f"{raw} isn't the file that was used")
    rows, columns = slice(*scene["rows"]), slice(*scene["columns"])
    with netCDF4.Dataset(raw) as f:
        fields, places = f[f"{SWATH}/Data Fields"], f[f"{SWATH}/Geolocation Fields"]
        light = fields["toa_radiance"]
        light.set_auto_mask(False)
        nm, width = light.wavelengths, light.fwhm
        values = np.moveaxis(light[:, rows, columns], 0, -1)
        maps = {n: np.asarray(fields[n][rows, columns]) for n in ANGLES}
        maps["cloud"] = np.asarray(fields["beta_cloud_mask"][rows, columns])
        maps["latitude"] = np.asarray(places["Latitude"][rows, columns])
        maps["longitude"] = np.asarray(places["Longitude"][rows, columns])
    if not (values > -999).all():
        raise ValueError(f"{name} has pixels without data")
    # W m-2 sr-1 um-1 is mW m-2 sr-1 nm-1
    parts = noise(values.astype(float))
    middle = np.median(values, axis=(0, 1))
    sigma = np.sqrt(parts[:, 0] + parts[:, 1] * np.maximum(middle, 0))
    low, high = values.min(axis=(0, 1)), values.max(axis=(0, 1))
    # whole numbers of 16 bits, fine enough for the noise where the range allows it
    step = np.maximum(sigma / CONFIG["steps"], (high - low) / 65534).astype("float32")
    counts = np.round((values - low) / step).astype("uint16")
    pixel = ("row", "column")
    data = xr.Dataset(
        {
            "counts": ((*pixel, "band"), counts),
            "step": ("band", step),
            "start": ("band", low.astype("float32")),
            "width": ("band", np.asarray(width, "float32"), {"units": "nm"}),
            "noise_start": ("band", parts[:, 0]),
            "noise_slope": ("band", parts[:, 1]),
            **{k: (pixel, v) for k, v in maps.items()},
        },
        coords={
            "wavelength": ("band", np.asarray(nm, "float64"), {"units": "nm"}),
            "row": np.arange(rows.start, rows.stop),
            "column": np.arange(columns.start, columns.stop),
        },
        attrs={
            "about": "radiance = start + step * counts, mW m-2 nm-1 sr-1; its noise is sqrt(noise_start + noise_slope * radiance)",
            "scene": scene["id"],
            "source": f"Tanager-1, Planet Labs PBC, {CONFIG['host']}",
            "licence": "CC BY 4.0",
        },
    )
    if scene["plumes"]:
        file = f"ql_ch4_json/{scene['id']}_ql_ch4_json.geojson"
        text = download(f"{CONFIG['host']}/{file}")
        if hashlib.sha256(text).hexdigest() != scene["plumes"]:
            raise ValueError(f"{file} isn't the file that was used")
        found = json.loads(text)["features"]
        data.attrs["plumes"] = json.dumps(
            [f["properties"] | {"at": f["geometry"]["coordinates"]} for f in found]
        )
    packed = {"counts": {"zlib": True, "complevel": 5, "shuffle": True}}
    file = HERE / "scenes" / f"{name}.nc"
    file.parent.mkdir(exist_ok=True)
    data.to_netcdf(file, encoding=packed)
    b = int(np.abs(nm - 2300).argmin())
    print(
        name,
        values.shape,
        f"{file.stat().st_size / 1e6:.0f} MB, at {nm[b]:.0f} nm: light {middle[b]:.3f}, noise {sigma[b]:.4f}, step {step[b]:.5f}",
    )


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        list(pool.map(cut, *zip(*CONFIG["scenes"].items(), strict=True)))
