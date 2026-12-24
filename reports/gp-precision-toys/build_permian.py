"""Methane sources seen from aircraft in 2019, counted on 5 km cells of the Permian Basin.

Run from the root of a geobench checkout, after `python scripts/fetch_record.py permian_plumes`:

    PYTHONPATH=src python build_permian.py data/permian_sources_5km.csv

The cells are those inside the convex hull of the sources, since the table lists what was
seen and not where the aircraft looked. Needs numpy, pandas, scipy and geobench.
"""

import sys

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from geobench.worlds.observers.plumes import read_plumes


CELL = 5.0  # km
sources = read_plumes("data/raw/permian_plumes/flights_2019.csv").first_seen()
place = sources.positions(centre_latitude=32.0) / 1e3  # km
low = np.floor(place.min(0) / CELL) * CELL
size = np.ceil((place.max(0) - low) / CELL).astype(int)
index = np.floor((place - low) / CELL).astype(int)
count = np.zeros(size, int)
np.add.at(count, tuple(index.T), 1)
i, j = np.indices(size).reshape(2, -1)
centre = low + (np.column_stack([i, j]) + 0.5) * CELL
inside = (Delaunay(place).find_simplex(centre) >= 0) | (count.ravel() > 0)
table = pd.DataFrame(
    {"east_km": centre[:, 0], "north_km": centre[:, 1], "sources": count.ravel()}
)[inside]
table.to_csv(sys.argv[1], index=False)
print(
    len(place),
    "sources,",
    len(table),
    "cells,",
    (table.sources == 0).mean().round(2),
    "empty, most",
    table.sources.max(),
    "mean",
    table.sources.mean().round(2),
    "variance/mean",
    (table.sources.var() / table.sources.mean()).round(2),
)
print(
    "east and north of",
    low,
    "from longitude",
    sources.longitudes.min(),
    "latitude",
    sources.latitudes.min(),
)
