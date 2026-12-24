"""Two satellite passes as tables: the clearest one, and the one with most doubtful readings.

    python build_sst.py        # reads data/pathfinder_2018{04,05}.npz

Among the day and night passes of April and May 2018 it picks the pass with the most good
readings (quality 4 or 5), and the pass with the most doubtful ones (quality 2 or 3).
Columns clear_0 to clear_4 say whether the pixel was good on the five next clearest passes:
hiding a reading where clear_k is 0 lays the real clouds of another day over the map.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "data"
RADIUS, CENTRE = 6371.0, (38.0, -60.0)  # km; the middle of the box
passes = {}
for month in ("201804", "201805"):
    stored = np.load(DATA / f"pathfinder_{month}.npz")
    lat, lon = stored["lat"], stored["lon"]
    for name in stored.files:
        if name.endswith("_t"):
            passes[name[:-2]] = stored[name], stored[name[:-1] + "q"]
good = {k: (q >= 4) for k, (_, q) in passes.items()}
doubtful = {k: ((q == 2) | (q == 3)).sum() for k, (_, q) in passes.items()}
clearest = sorted(good, key=lambda k: good[k].sum(), reverse=True)
north, east = np.meshgrid(
    np.radians(lat - CENTRE[0]) * RADIUS,
    np.radians(lon - CENTRE[1]) * RADIUS * np.cos(np.radians(CENTRE[0])),
    indexing="ij",
)
for file, chosen in (
    ("sst_clearest_pass", clearest[0]),
    ("sst_doubtful_pass", max(doubtful, key=doubtful.get)),
):
    sst, quality = passes[chosen]
    others = [k for k in clearest if k != chosen][:5]
    row, column = np.indices(sst.shape)
    table = dict(
        row=row, column=column, east_km=east, north_km=north, sst_c=sst, quality=quality
    )
    table |= {f"clear_{i}": good[k].astype(int) for i, k in enumerate(others)}
    table = pd.DataFrame({k: v.ravel() for k, v in table.items()})
    table[table["quality"] >= 1].to_csv(
        DATA / f"{file}.csv.gz", index=False, float_format="%.3f"
    )
    counts = np.bincount(quality.ravel(), minlength=6)
    print(
        file,
        chosen,
        "readings by quality 0 to 5:",
        counts,
        "hidden share:",
        [
            round(float((good[chosen] & ~good[k]).sum() / good[chosen].sum()), 2)
            for k in others
        ],
        others,
    )
