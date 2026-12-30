"""Three targets at thousands of United States stations in 2017: the hottest reading, a wet
day, and the number of days with 50 mm of rain or more.

    curl -O https://noaa-ghcn-pds.s3.amazonaws.com/csv.gz/by_year/2017.csv.gz   # about 180 MB
    curl -O https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-stations.txt
    python build_us_stations.py 2017.csv.gz ghcnd-stations.txt data

The same archive (NOAA GHCN-Daily) as geobench's record `spanish_network`. Needs numpy and
pandas. The rules that pick stations and the day are below, so nothing was picked by eye.
"""

import sys

import numpy as np
import pandas as pd


RADIUS = 6371.0  # km
CENTRE = (37.5, -96.0)  # the map is Albers equal-area with parallels 29.5 and 45.5 °N
MORNING = [
    "0600",
    "0700",
    "0800",
    "0900",
]  # gauges read then share nearly the same 24 h


def albers(lat, lon):
    """East and north of the centre   [km], areas kept."""
    lat, lon, south, north = (np.radians(a) for a in (lat, lon, 29.5, 45.5))
    lat0, lon0 = np.radians(CENTRE)
    n = (np.sin(south) + np.sin(north)) / 2
    c = np.cos(south) ** 2 + 2 * n * np.sin(south)
    radius = lambda a: RADIUS * np.sqrt(c - 2 * n * np.sin(a)) / n
    angle = n * (lon - lon0)
    return radius(lat) * np.sin(angle), radius(lat0) - radius(lat) * np.cos(angle)


def main(year_file, station_file, out):
    names = ["station", "date", "element", "value", "measure", "flag", "source", "time"]
    parts = []
    for part in pd.read_csv(
        year_file, header=None, names=names, dtype=str, chunksize=2_000_000
    ):
        us = part["station"].str.startswith("US") & part["element"].isin(
            ["TMAX", "PRCP"]
        )
        parts.append(part[us])
    rows = pd.concat(parts)
    rows["value"] = rows["value"].astype(float) / 10  # tenths of °C and of mm
    rows["date"] = pd.to_datetime(rows["date"])

    spans = [(0, 11), (12, 20), (21, 30), (31, 37), (38, 40)]
    places = pd.read_fwf(
        station_file,
        colspecs=spans,
        header=None,
        names=["station", "latitude", "longitude", "height_m", "state"],
    ).set_index("station")
    lower48 = places["latitude"].between(24.5, 49.5) & places["longitude"].between(
        -125, -66.5
    )
    places = places[
        lower48 & (places["height_m"] > -100)
    ]  # -999.9 stands for no height
    rows = rows[rows["station"].isin(places.index) & rows["flag"].isna()]

    def table(target):
        found = places.join(target, how="inner").reset_index()
        found["east_km"], found["north_km"] = albers(
            found["latitude"], found["longitude"]
        )
        return found.drop_duplicates(["latitude", "longitude"])

    # GEV: the hottest reading of 2017 where 95 % of the days of May to September were read
    highs = rows[rows["element"] == "TMAX"]
    summer = highs[highs["date"].dt.month.between(5, 9)].groupby("station").size()
    highs = highs[highs["station"].isin(summer.index[summer >= 0.95 * 153])]
    at = highs.loc[highs.groupby("station")["value"].idxmax()].set_index("station")
    hottest = table(
        at.rename(columns={"value": "hottest_c", "date": "hottest_day"})[
            ["hottest_c", "hottest_day"]
        ]
    )

    # Bernoulli: the day of 2017 closest to half wet, at gauges read in the morning
    rain = rows[(rows["element"] == "PRCP") & rows["time"].isin(MORNING)]
    share = (rain["value"] >= 1.0).groupby(rain["date"]).mean()
    day = (share - 0.5).abs().idxmin()
    rain = rain[rain["date"] == day].set_index("station")["value"]
    wet = table(pd.DataFrame({"rain_mm": rain, "wet": (rain >= 1.0).astype(int)}))

    # Poisson: days of 50 mm or more, at gauges that read 95 % of the year
    rain = rows[rows["element"] == "PRCP"].groupby("station")["value"]
    heavy = table(
        pd.DataFrame(
            {
                "heavy_days": rain.agg(lambda v: (v >= 50).sum()),
                "days_read": rain.size(),
            }
        ).query("days_read >= 347")
    )

    heavy.to_csv(f"{out}/us_heavy_days_2017.csv", index=False, float_format="%.4f")
    print(
        len(heavy),
        heavy["heavy_days"].value_counts().sort_index().to_dict(),
        heavy["heavy_days"].var() / heavy["heavy_days"].mean(),
    )
    hottest.to_csv(f"{out}/us_hottest_2017.csv", index=False, float_format="%.4f")
    wet.to_csv(f"{out}/us_wet_day.csv", index=False, float_format="%.4f")
    print(len(hottest), hottest["hottest_c"].describe().round(1).to_dict())
    print(hottest["hottest_day"].value_counts().head(3))
    print(
        day.date(),
        len(wet),
        int(wet["wet"].sum()),
        wet["station"].str[:3].value_counts().to_dict(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
