"""Cut training ground out of Tanager-1's open pictures: eight deserts, eight cities, and
four scenes with published plumes and their masks. Not a stage."""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4  # noqa: F401  (before rasterio: both bring a library for HDF5)
import h5py
import numpy as np
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-advanced-filters"))  # reads parts of a file

from fetch_archive import SWATH, Remote  # noqa: E402
from hunt import read_scene, side_lengths  # noqa: E402


CONFIG = read_settings(__file__)
BLOCK = 2**21  # bytes that are read at once


def mask_of(scene, latitude, longitude):
    """Carbon Mapper's masks of a scene on its own pixels, and the plumes' sources.

    Planet publishes the masks on a map of 30 m, so each pixel takes the nearest."""
    name = scene["id"]
    raw = download(f"{CONFIG['host']}/ortho_ql_ch4/{name}_ortho_ql_ch4.tif")
    with rasterio.MemoryFile(raw) as file, file.open() as map_:
        places = transform("EPSG:4326", map_.crs, longitude.ravel(), latitude.ravel())
        r, c = (np.asarray(v, int) for v in rowcol(map_.transform, *places))
        values = map_.read(1)
    inside = (r >= 0) & (c >= 0) & (r < values.shape[0]) & (c < values.shape[1])
    mask = np.zeros(latitude.size, bool)
    mask[inside] = values[r[inside], c[inside]] > 0
    text = download(f"{CONFIG['host']}/ql_ch4_json/{name}_ql_ch4_json.geojson")
    plumes = []
    for one in json.loads(text)["features"]:
        east, north = one["geometry"]["coordinates"]
        away = np.hypot(
            latitude - north, (longitude - east) * np.cos(np.deg2rad(north))
        )
        row, column = np.unravel_index(away.argmin(), away.shape)
        if away.min() * 111195 > 100:
            continue  # the source isn't in this piece of the scene
        about = one["properties"]
        plumes.append(
            dict(
                name=about["plume_id"][-1],
                row=int(row),
                column=int(column),
                rate=about["emission"],
                wind=about["wind_speed_avg"],
                quality=about["plume_quality"],
            )
        )
    return mask.reshape(latitude.shape), plumes


def cut(name, scene):
    """Write `ground/<name>.npz`."""
    file = f"basic_radiance_hdf5/{scene['id']}_basic_radiance_hdf5.h5"
    with h5py.File(io.BufferedReader(Remote(f"{CONFIG['host']}/{file}"), BLOCK)) as f:
        fields, places = f[f"{SWATH}/Data Fields"], f[f"{SWATH}/Geolocation Fields"]
        light = fields["toa_radiance"]
        nm = light.attrs["wavelengths"]
        bands = np.flatnonzero((nm > CONFIG["window"][0]) & (nm < CONFIG["window"][1]))
        rows = slice(*scene["rows"])
        values = np.moveaxis(light[bands[0] : bands[-1] + 1, rows], 0, -1)
        latitude, longitude = (
            places[k][rows].astype(float) for k in ("Latitude", "Longitude")
        )
        about = dict(
            nm=nm[bands],
            width=light.attrs["fwhm"][bands],
            cloud=fields["beta_cloud_mask"][rows].astype("uint8"),
            sun=float(np.median(fields["sun_zenith"][rows])),
            view=float(np.median(fields["sensor_zenith"][rows])),
            pixel=side_lengths(latitude, longitude),  # m, along the flight and across
        )
    step = CONFIG["noise"] / CONFIG["steps"]
    about["cloud"][(values <= -999).any(-1)] = 1  # no data
    counts = np.clip(np.round(values / step), 0, 65535)
    about["cloud"][(counts == 65535).any(-1)] = 1  # a glint, too bright to be saved
    if scene["kind"] == "plumes":
        mask, plumes = mask_of(scene, latitude, longitude)
        about |= dict(mask=mask, plumes=json.dumps(plumes))
    np.savez_compressed(
        HERE / f"ground/{name}.npz", counts=counts.astype("uint16"), step=step, **about
    )
    print(name, counts.shape, f"clouds {about['cloud'].mean():.1%}", flush=True)


def beside():
    """Write `ground/beside.npz`: the published masks of the scene of chapter 12."""
    source = read_settings(HERE.parent / "ftm-matched-filter/cut_scenes.py")
    data = read_scene(CONFIG["beside"], *CONFIG["window"])
    mask, plumes = mask_of(
        source["scenes"][CONFIG["beside"]],
        data.latitude.values,
        data.longitude.values,
    )
    np.savez_compressed(
        HERE / "ground/beside.npz", mask=mask, plumes=json.dumps(plumes)
    )
    print("beside", mask.sum(), len(plumes))


if __name__ == "__main__":
    (HERE / "ground").mkdir(exist_ok=True)
    beside()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(cut, *zip(*CONFIG["scenes"].items(), strict=True)))
