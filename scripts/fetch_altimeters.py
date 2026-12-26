"""Get the passes and the maps that `map_altimeters.py` reads.

``challenge`` takes the files of a mapping challenge from its own server::

    pixi run -e mapping python scripts/fetch_altimeters.py challenge gulf_stream_2019

The rest comes from Copernicus Marine. It needs the `copernicusmarine` package, which no
environment of this repository holds, and an account in
COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD::

    uvx --with xarray,netcdf4,cyclopts,pyyaml,loguru --from copernicusmarine python \\
        scripts/fetch_altimeters.py tracks j3
    ... scripts/fetch_altimeters.py glorys-std
    ... scripts/fetch_altimeters.py passes mediterranean_2021 c2n
    ... scripts/fetch_altimeters.py mean-topography mediterranean_2021
"""

from __future__ import annotations

import re
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import cyclopts
import numpy as np
import xarray as xr
import yaml
from loguru import logger


REPOSITORY = Path(__file__).resolve().parent.parent
DATA = REPOSITORY / "data"
RAW = DATA / "raw"

app = cyclopts.App(help="Get what the sea level maps are made from and scored on.")


@app.command
def tracks(mission: str, year: int = 2016) -> None:
    """The sea level along the tracks of a satellite, in the box of the challenge.

    Args:
        mission: Its name in the archive, such as ``alg`` or ``j3``.
        year: The year.
    """
    import copernicusmarine

    parts = []
    with tempfile.TemporaryDirectory() as raw:
        copernicusmarine.get(
            dataset_id=f"cmems_obs-sl_glo_phy-ssh_my_{mission}-l3-duacs_PT1S",
            filter=f"*_{year}????_*.nc",
            output_directory=raw,
            no_directories=True,
        )
        for path in sorted(Path(raw).glob("*.nc")):
            with xr.open_dataset(path) as day:
                inside = _inside(
                    day["longitude"].values,
                    day["latitude"].values,
                    {"lon": [285, 315], "lat": [23, 53]},
                )
                parts.append(day.isel(time=np.flatnonzero(inside)).load())
    folder = DATA / "raw" / f"tracks_{year}"
    folder.mkdir(parents=True, exist_ok=True)
    whole = xr.concat(parts, "time").sortby("time")
    whole.to_netcdf(folder / f"dt_gulfstream_{mission}_{year}.nc")


@app.command
def glorys_std() -> None:
    """How much the sea level of GLORYS varies in time by place, 2010 to 2015."""
    import copernicusmarine

    with tempfile.TemporaryDirectory() as raw:
        copernicusmarine.subset(
            dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
            variables=["zos"],
            minimum_longitude=-66,
            maximum_longitude=-54,
            minimum_latitude=32,
            # land starts at 44° N
            maximum_latitude=43.3,
            start_datetime="2010-01-01",
            end_datetime="2015-12-31",
            output_directory=raw,
            output_filename="zos.nc",
        )
        with xr.open_dataset(Path(raw) / "zos.nc") as file:
            every = {
                "latitude": slice(None, None, 3),
                "longitude": slice(None, None, 3),
            }
            std = file["zos"].isel(every).load().std("time", skipna=False)
    std = std.rename(latitude="lat", longitude="lon").astype("float32").rename("std")
    std = std.assign_coords(lon=std["lon"] % 360)
    std.attrs = {"units": "m", "source": "GLORYS12 zos, 2010 to 2015, std in time"}
    (DATA / "processed").mkdir(exist_ok=True)
    std.to_netcdf(DATA / "processed" / "gulf_stream_glorys_std.nc")


def _settings(name: str) -> dict[str, Any]:
    path = REPOSITORY / "configs" / "mapping" / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _inside(lon: np.ndarray, lat: np.ndarray, box: dict[str, Any]) -> np.ndarray:
    (west, east), (south, north) = box["lon"], box["lat"]
    lon = lon % 360
    return (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)


@app.command
def passes(name: str, *missions: str) -> None:
    """The sea level along the tracks of satellites, over the months of an experiment.

    Args:
        name: The experiment of ``configs/mapping``, whose ``fetch`` names the archive's
            dataset, the months and the box.
        missions: The satellites, such as ``alg``.
    """
    import copernicusmarine

    settings = _settings(name)
    source = settings["fetch"]
    months = "|".join(month.replace("-", "") for month in source["months"])
    for mission in missions:
        parts = []
        with tempfile.TemporaryDirectory() as raw:
            copernicusmarine.get(
                dataset_id=source["dataset"].format(mission=mission),
                regex=rf".*_({months})\d\d_\d+\.nc",
                output_directory=raw,
                no_directories=True,
            )
            for path in sorted(Path(raw).glob("*.nc")):
                with xr.open_dataset(path) as day:
                    inside = _inside(
                        day["longitude"].values, day["latitude"].values, source["box"]
                    )
                    parts.append(day.isel(time=np.flatnonzero(inside)).load())
        folder = DATA / "raw" / settings["record"]
        folder.mkdir(parents=True, exist_ok=True)
        whole = xr.concat(parts, "time").sortby("time")
        whole.to_netcdf(folder / settings["passes"].format(mission=mission))


@app.command
def mean_topography(name: str) -> None:
    """The mean topography around the box of an experiment, from Copernicus Marine.

    Args:
        name: The experiment, whose ``fetch`` names the dataset as ``topography``.
    """
    import copernicusmarine

    settings = _settings(name)
    source = settings["fetch"]
    (west, east), (south, north) = source["box"]["lon"], source["box"]["lat"]
    mean = copernicusmarine.open_dataset(
        dataset_id=source["topography"],
        minimum_longitude=west,
        maximum_longitude=east,
        minimum_latitude=south,
        maximum_latitude=north,
        variables=["mdt"],
    )
    folder = DATA / "raw" / settings["record"]
    folder.mkdir(parents=True, exist_ok=True)
    mean = mean.rename(latitude="lat", longitude="lon").load()
    mean.to_netcdf(folder / settings["topography"]["file"])


@app.command
def challenge(name: str) -> None:
    """The passes and the published maps of a challenge, cut to the box around an area.

    A file that is there is not made again.

    Args:
        name: The experiment, whose ``fetch`` names the ``server``, the folder of the
            daily files of each satellite in ``tracks``, that of the published ``maps``,
            the first and the last day, and the box.
    """
    settings = _settings(name)
    source = settings["fetch"]
    first, last = (np.datetime64(day, "D") for day in source["days"])
    folder = RAW / settings["record"]
    folder.mkdir(parents=True, exist_ok=True)

    def cut_passes(day: xr.Dataset) -> xr.Dataset:
        lon, lat = day["longitude"].values, day["latitude"].values
        inside = np.flatnonzero(_inside(lon, lat, source["box"]))
        return day[source["variables"]].isel(time=inside)

    def cut_maps(day: xr.Dataset) -> xr.Dataset:
        places = {"longitude": "lon", "latitude": "lat"}
        day = day.rename(places)[["adt", "sla"]].rename(adt="ssh")
        day = day.assign_coords(lon=day["lon"] % 360).sortby("lon")
        ends = {axis: slice(*source["box"][axis]) for axis in ("lon", "lat")}
        return day.sel(ends).astype("float32")

    wanted = {
        settings["passes"].format(mission=mission): (where, cut_passes)
        for mission, where in source["tracks"].items()
    }
    wanted |= {file: (where, cut_maps) for file, where in source["maps"].items()}
    for file, (where, cut) in wanted.items():
        if (folder / file).exists():
            continue
        days = _daily_files(source["server"], where, first, last)
        whole = _joined(days, cut)
        # a file that is still being written has another name
        partial = folder / f"{file}.partial"
        whole.to_netcdf(partial)
        partial.rename(folder / file)
        logger.info(f"{file}: {len(days)} days, {whole.sizes['time']} times")


def _daily_files(
    server: dict[str, str], where: str, first: np.datetime64, last: np.datetime64
) -> list[str]:
    """The addresses of the daily files in a folder, over some days."""
    years = range(first.item().year, last.item().year + 1)
    folders = dict.fromkeys(where.format(year=year) for year in years)
    found = {}
    for folder in folders:
        try:
            with urlopen(f"{server['catalog']}/{folder}/catalog.html") as page:
                listed = page.read().decode()
        except HTTPError as error:
            # a satellite has no folder for a year it did not fly
            if error.code != 404:
                raise
            logger.warning(f"the server has no {folder}")
            continue
        names = re.findall(r"/([^/']*_(\d{8})_\d+\.nc)'", listed)
        for file, day in names:
            if first <= np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}") <= last:
                found[day] = f"{server['files']}/{folder}/{file}"
    return [found[day] for day in sorted(found)]


def _joined(
    addresses: list[str], cut: Callable[[xr.Dataset], xr.Dataset]
) -> xr.Dataset:
    """What is kept of each file, one after the other in time."""

    def kept(address: str) -> xr.Dataset:
        with tempfile.NamedTemporaryFile(suffix=".nc") as file:
            with urlopen(address) as answer:
                file.write(answer.read())
            file.flush()
            with open_file, xr.open_dataset(file.name) as day:
                return cut(day).load()

    # netCDF4 is not safe in threads: they only wait for the server
    open_file = threading.Lock()
    with ThreadPoolExecutor(8) as threads:
        parts = list(threads.map(kept, addresses))
    return xr.concat(parts, "time").sortby("time")


if __name__ == "__main__":
    app()
