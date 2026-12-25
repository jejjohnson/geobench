"""Get from Copernicus Marine what tunes the maps of `map_altimeters.py`.

It needs the `copernicusmarine` package, which no environment of this repository holds,
and an account in COPERNICUSMARINE_SERVICE_USERNAME and _PASSWORD::

    uvx --with xarray,netcdf4,cyclopts --from copernicusmarine python \\
        scripts/fetch_altimeters.py tracks j3
    ... scripts/fetch_altimeters.py glorys-std
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cyclopts
import numpy as np
import xarray as xr


DATA = Path(__file__).resolve().parent.parent / "data"

app = cyclopts.App(help="Get what tunes the maps from Copernicus Marine.")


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
                lon, lat = day["longitude"].values % 360, day["latitude"].values
                inside = (lon >= 285) & (lon <= 315) & (lat >= 23) & (lat <= 53)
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


if __name__ == "__main__":
    app()
