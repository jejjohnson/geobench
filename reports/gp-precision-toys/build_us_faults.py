"""One day's highest temperature at US stations, with the readings that failed NOAA's checks.

    python build_us_faults.py 2017.csv.gz ghcnd-stations.txt data      # files as in build_us_stations.py

The day is the one of 2017 with the most gross faults: failed readings more than 10 °C from
the average of the eight nearest sound ones, after 6.5 °C per km of height. Stations read before 4 pm are left
out: the high they report is mostly that of the day before. `failed` is 1 where GHCN-Daily
gives a quality flag, `flag` is its letter, and `fold` is the fifth of the stations a reading is hidden with.
"""

import sys

import numpy as np
import pandas as pd
from build_us_stations import albers
from scipy.spatial import cKDTree


def count_gross(of):
    """How many failed readings of one day are more than 10 °C from the sound ones around."""
    failed, sound = of[of["flag"].notna()], of[of["flag"].isna()]
    if failed.empty:
        return 0
    near = cKDTree(sound[["east_km", "north_km"]]).query(
        failed[["east_km", "north_km"]], k=8
    )[1]
    climb = (
        failed["height_m"].to_numpy()[:, None] - sound["height_m"].to_numpy()[near]
    ) / 1000
    expected = (sound["high_c"].to_numpy()[near] - 6.5 * climb).mean(1)
    return int((np.abs(failed["high_c"].to_numpy() - expected) > 10).sum())


def main(year_file, station_file, out):
    names = ["station", "date", "element", "value", "measure", "flag", "source", "time"]
    parts = []
    for part in pd.read_csv(
        year_file, header=None, names=names, dtype=str, chunksize=2_000_000
    ):
        late = part["time"].isna() | (part["time"].fillna("0").astype(int) >= 1600)
        parts.append(
            part[
                part["station"].str.startswith("US")
                & (part["element"] == "TMAX")
                & late
            ]
        )
    rows = pd.concat(parts)
    places = pd.read_fwf(
        station_file,
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (38, 40)],
        header=None,
        names=["station", "latitude", "longitude", "height_m", "state"],
    ).set_index("station")
    lower48 = places["latitude"].between(24.5, 49.5) & places["longitude"].between(
        -125, -66.5
    )
    places = places[lower48 & (places["height_m"] > -100)]
    rows = rows[rows["station"].isin(places.index)]
    rows = rows.join(places, on="station")
    rows["east_km"], rows["north_km"] = albers(rows["latitude"], rows["longitude"])
    rows["high_c"] = rows["value"].astype(float) / 10
    gross = {day: count_gross(of) for day, of in rows.groupby("date")}
    day = max(gross, key=gross.get)
    rows = rows[rows["date"] == day].set_index("station")
    table = places.join(
        pd.DataFrame(
            {
                "high_c": rows["high_c"],
                "failed": rows["flag"].notna().astype(int),
                "flag": rows["flag"],
            }
        ),
        how="inner",
    ).reset_index()
    table["east_km"], table["north_km"] = albers(table["latitude"], table["longitude"])
    table = table.drop_duplicates(["latitude", "longitude"]).reset_index(drop=True)
    table["fold"] = np.random.default_rng(0).permutation(len(table)) % 5
    table.to_csv(f"{out}/us_faults_{day}.csv", index=False, float_format="%.5g")
    print(
        day,
        len(table),
        "stations,",
        table["failed"].sum(),
        "failed,",
        gross[day],
        "gross",
    )
    print(
        table["high_c"].describe().round(1).to_dict(),
        table["flag"].value_counts().to_dict(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
