"""The pictures that people labelled, and the plumes of 2021 that they published, from
Zenodo (Schuit et al., 2023, CC BY 4.0). Not a stage: it downloads 420 MB once."""

import netCDF4
import numpy as np
from orbits import HERE

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELDS = dict(
    gas="xch4",
    latitude="latitude",
    longitude="longitude",
    albedo="albedo_SWIR",
    aerosol="aerosol_optical_thickness_SWIR",
    pressure="surface_pressure",
    misfit="chi2",
    east="windspeed_east_u10",
    north="windspeed_north_v10",
    land="landflag_science",
)


def read(name):
    """The pictures of one file, 32 x 32 pixels each, holes as not-a-number."""
    path = HERE / "raw" / CONFIG["files"][name]
    with netCDF4.Dataset(path) as d:
        out = {k: np.ma.filled(d[v][:].astype("f4"), np.nan) for k, v in FIELDS.items()}
        out["orbit"] = np.asarray(d["orbit_number"][:])
        out["label"] = np.asarray(d["manual_label"][:]).astype(str)
    # no class of ground is a huge number   [-]
    out["land"] = np.where(np.abs(out["land"]) < 100, out["land"], np.nan)
    for k in set(FIELDS) - {"gas", "latitude", "longitude"}:
        # the largest number of two bytes stands for all that is larger
        out[k] = out[k].clip(-65504, 65504).astype("f2")
    return out


if __name__ == "__main__":
    for folder in ("raw", "data"):
        (HERE / folder).mkdir(exist_ok=True)
    for name, file in CONFIG["files"].items():
        path = HERE / "raw" / file
        if not path.exists():
            path.write_bytes(download(CONFIG["record"].format(name=file)))
        made = read(name)
        np.savez_compressed(HERE / f"data/labels_{name}.npz", **made)
        print(name, len(made["orbit"]))
    (HERE / "data/published.csv").write_bytes(download(CONFIG["published"]))
