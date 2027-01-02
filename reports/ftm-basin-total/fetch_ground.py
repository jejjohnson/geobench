"""Writes `data/ground.npz` and `data/weekly.csv`: what stands on the ground of the basin
and what others say it gives off, cut from files that were downloaded by hand into one
folder (`uv run ... python fetch_ground.py FOLDER`). Not a stage: the wells' file alone is
3.8 GB.

- `ogim.gpkg`: the Oil and Gas Infrastructure Mapping database v3.1, zenodo.org/records/24505991
- `permian_sites.csv`: 500 estimates of 131,934 sites, zenodo.org/records/16740519
- `Gridded_GHGI_Methane_v2_2018.nc`, `Express_Extension_Gridded_GHGI_Methane_v2_2020.nc`:
  the EPA's list on a map, zenodo.org/records/8367082
- `tropomi_ch4_22.p` to `_25.p`: weekly fits to TROPOMI, zenodo.org/records/17862304
"""

import pickle
import sqlite3
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.csv
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from wide import AREA, CONFIG as WIDE, DEGREE, HERE, cell_of, inside

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BOX = WIDE["regions"]["new_mexico"]
ALLOWED = ("xarray", "numpy", "pandas", "builtins")
PLAIN = ("slice", "dict", "list", "set", "tuple", "int", "float", "str", "getattr")


class Careful(pickle.Unpickler):
    """Opens a pickle that holds an xarray, and nothing that could run."""

    def find_class(self, module, name):
        if module.split(".")[0] not in ALLOWED or (
            module == "builtins" and name not in PLAIN
        ):
            raise ValueError(f"{module}.{name} isn't allowed in this file")
        return super().find_class(module, name)


def places(folder, layer, columns):
    """The entries of a layer of the wells' database in the box of the cut."""
    south, north, west, east = CONFIG["cut"]
    with sqlite3.connect(f"file:{folder / 'ogim.gpkg'}?mode=ro", uri=True) as base:
        found = base.execute(
            f'select id from "rtree_{layer}_geom" '
            "where maxx >= ? and minx <= ? and maxy >= ? and miny <= ?",
            (west, east, south, north),
        ).fetchall()
        out = []
        for k in range(0, len(found), 900):
            ids = ",".join(str(i) for (i,) in found[k : k + 900])
            out += base.execute(
                f'select {",".join(columns)} from "{layer}" where fid in ({ids})'
            ).fetchall()
    return pd.DataFrame(out, columns=columns)


def on_map(lat, lon, values):
    """A sum of values by cell of the map."""
    cell = cell_of(lat, lon)
    on = cell >= 0
    return np.bincount(cell[on], np.asarray(values, float)[on], AREA.size)


def sites(lat, lon):
    """Which site each well belongs to: wells within some metres of each other are one."""
    at = np.c_[lat, lon * np.cos(np.radians(np.mean(lat)))] * DEGREE
    near = cKDTree(at).sparse_distance_matrix(cKDTree(at), CONFIG["apart"] / 1e3)
    return connected_components(near + near.T, directed=False)[1]


def wells(folder):
    """Output and wells by cell, the wells' sites in the box, and the big plants there."""
    head = ["LATITUDE", "LONGITUDE"]
    made = places(
        folder, "Oil_and_Natural_Gas_Production", [*head, "GAS_MCF", "OIL_BBL"]
    )
    made = made[(made.GAS_MCF > 0) | (made.OIL_BBL > 0)]
    lat, lon = made.LATITUDE.to_numpy(), made.LONGITUDE.to_numpy()
    gas, oil = made.GAS_MCF.clip(0).to_numpy(), made.OIL_BBL.clip(0).to_numpy()
    drilled = places(folder, "Oil_and_Natural_Gas_Wells", [*head, "OGIM_STATUS"])
    drilled = drilled[drilled.OGIM_STATUS == "PRODUCING"]
    m = inside(BOX, lat, lon)
    site = sites(lat[m], lon[m])
    count = np.bincount(site)
    out = dict(
        gas=on_map(lat, lon, gas),
        oil=on_map(lat, lon, oil),
        wells=on_map(drilled.LATITUDE, drilled.LONGITUDE, np.ones(len(drilled))),
        site_lat=np.bincount(site, lat[m]) / count,
        site_lon=np.bincount(site, lon[m]) / count,
        site_gas=np.bincount(site, gas[m]),
        site_oil=np.bincount(site, oil[m]),
        gas_box=gas[m].sum(),
        gas_area=gas[inside(WIDE["regions"]["permian"], lat, lon)].sum(),
    )
    for name, layer in CONFIG["plants"].items():
        p = places(folder, layer, head)
        p = p[inside(BOX, p.LATITUDE.to_numpy(), p.LONGITUDE.to_numpy())]
        out[f"{name}_lat"], out[f"{name}_lon"] = p.to_numpy().T
    return out


def teams(folder):
    """The sites of the ground teams: gas and count by size for each estimate, and one
    estimate in full."""
    table = pyarrow.csv.read_csv(folder / "permian_sites.csv")
    edges = np.array(CONFIG["sizes"])
    gas, count = [], []
    for column in table.columns:
        rate = np.nan_to_num(column.to_numpy())
        which = np.digitize(rate, edges)
        gas.append(np.bincount(which, rate, len(edges) + 1) / 1e3)
        count.append(np.bincount(which, minlength=len(edges) + 1))
    first = np.sort(np.nan_to_num(table.columns[0].to_numpy())).astype("f4")
    return dict(
        team_gas=np.stack(gas),
        team_count=np.stack(count),
        team_edges=edges,
        team_one=first,  # every site of the first estimate, kg/h
    )


def listed(folder):
    """The EPA's list by cell and by kind, t/h."""
    out = {}
    for year, name in CONFIG["lists"].items():
        with h5py.File(folder / name) as held:
            area = np.squeeze(held["grid_cell_area"][:])
            lon, lat = np.meshgrid(held["lon"][:], held["lat"][:])
            cut = cell_of(lat.ravel(), lon.ravel()) >= 0
            m = inside(BOX, lat, lon)
            for kind, parts in CONFIG["kinds"].items():
                flux = sum(
                    np.nan_to_num(np.squeeze(held[k][:]))
                    for k in held
                    if k.startswith("emi") and any(p in k for p in parts)
                )
                # molecules / cm2 / s to t/h
                rate = flux * area * 16.0425 / 6.022e23 / 1e6 * 3600
                out[f"list_{year}_{kind}"] = on_map(
                    lat.ravel()[cut], lon.ravel()[cut], rate.ravel()[cut]
                )
                out[f"list_{year}_{kind}_box"] = rate[m].sum()
    return out


def weekly(folder):
    """The published weekly fits over our two regions, t/h: an edge cell counts by the
    share of it that is inside, and in `touched` in full."""
    rows = []
    for week, start in CONFIG["weeks"].items():
        for kind in ("", "og_"):
            with open(folder / f"tropomi_ch4_{kind}{week}.p", "rb") as file:
                held = Careful(file).load()
            lat, lon = held.lat.values, held.lon.values
            tall, broad = lat[1] - lat[0], lon[1] - lon[0]
            area = (DEGREE * 1e3) ** 2 * tall * broad * np.cos(np.radians(lat))
            rate = np.nan_to_num(np.squeeze(held.values)) * area[:, None] * 3.6
            for region, (south, north, west, east) in WIDE["regions"].items():
                a = np.minimum(lat + tall / 2, north) - np.maximum(
                    lat - tall / 2, south
                )
                b = np.minimum(lon + broad / 2, east) - np.maximum(
                    lon - broad / 2, west
                )
                share = np.outer(a.clip(0) / tall, b.clip(0) / broad)
                rows.append(
                    dict(
                        start=start,
                        kind="oil and gas" if kind else "all",
                        region=region,
                        rate=(rate * share).sum().round(2),
                        touched=rate[share > 0].sum().round(2),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    weekly(folder).to_csv(HERE / "data/weekly.csv", index=False)
    np.savez_compressed(
        HERE / "data/ground.npz", **wells(folder), **teams(folder), **listed(folder)
    )
