"""Writes `data/methanesat.npz`: what MethaneSAT saw over the box, in the maps of
emission that Bushey and others made from nine pictures of the Permian
(zenodo.org/records/21792549, CC BY 4.0). Not a stage: it is called with the folder that
holds the files."""

import sys
from pathlib import Path

import numpy as np
from field import COLUMNS, HERE, ROWS, km, square
from scipy.io import netcdf_file

from geobench.tutorials.settings import read_settings


EMPTY = read_settings(__file__)["empty"]


def picture(path):
    """One picture: when, and for each small square of the box the emission (t/h), its
    error, and the gas over the background (ppb). A nan where it saw nothing."""
    h = netcdf_file(path, mmap=False)
    v = {k: x[:].astype(float) for k, x in h.variables.items() if x.shape}

    def by_square(name, lat, lon, mean):
        lon, lat = np.meshgrid(v[lon], v[lat], indexing="ij")
        k = square(km(lat, lon))
        m = (k >= 0) & (v[name] < EMPTY)
        count = np.bincount(k[m], minlength=ROWS * COLUMNS)
        total = np.bincount(k[m], v[name][m], ROWS * COLUMNS)
        return np.where(
            count > 0, total / np.where(mean, np.maximum(count, 1), 1), np.nan
        )

    # the file's `enhancements` are empty, so we take the readings minus the background
    v["extra"] = np.where(
        (v["observations"] < EMPTY) & (v["background"] < EMPTY),
        v["observations"] - v["background"],
        np.inf,
    )
    time = h.file_l3.decode().split("_")[6]
    return (
        f"{time[:4]}-{time[4:6]}-{time[6:8]}T{time[9:11]}:{time[11:13]}",
        by_square("area_emissions_kg_hr", "latitude", "longitude", False) / 1e3,
        by_square("area_emissions_stdev_kg_hr", "latitude", "longitude", False) / 1e3,
        by_square("extra", "latitude_obs", "longitude_obs", True),
        float(h.total_area_emissions_kg_hr) / 1e3,
    )


if __name__ == "__main__":
    rows = sorted(picture(p) for p in Path(sys.argv[1]).glob("*.nc"))
    time, rate, error, extra, total = zip(*rows, strict=True)
    np.savez_compressed(
        HERE / "data/methanesat.npz",
        time=np.array(time, "datetime64[m]"),
        rate=np.stack(rate),
        error=np.stack(error),
        extra=np.stack(extra),
        total=np.array(total),  # of the whole picture, t/h
    )
