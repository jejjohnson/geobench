"""March 2024 at the edge of the ice off Labrador, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-linear-observations/fetch_sst.py

Three products of Copernicus Marine, none of which needs an account, in the box 61 to 41° W and 42 to 57° N:

- `pixels.csv.gz`: the sea surface temperature of one microwave radiometer (AMSR2, retrieved by Remote
  Sensing Systems), on a quarter-degree grid. Quality 4 and 5.
- `infrared.csv.gz`: the temperature of several infrared radiometers, on a tenth-degree grid. Quality 5.
- `ice.csv.gz`: the cells of OSI SAF's 25 km grid that are land, or hold more than 15 % of ice.
- `edge.csv.gz`: the line of 15 % of ice, one point every 20 km.

Both temperatures are Ifremer's L3S (SST_GLO_SST_L3S_NRT_OBSERVATIONS_010_010), adjusted to a common
reference. The adjustment is smooth and removes the offset between the sensors, so what we compare is the
detail and not the average.
"""

import urllib.request
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
from contourpy import contour_generator
from model import HERE, to_km, to_lonlat

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STORE = "https://s3.waw3-1.cloudferro.com"
SST = (
    STORE
    + "/mdl-native-06/native/SST_GLO_SST_L3S_NRT_OBSERVATIONS_010_010/cmems_obs-sst_glo_phy_l3s_{band}_P1D-m_202311/2024/03/202403{day:02d}000000-IFR-L3S_GHRSST-SSTfnd-ODYSSEA-GLOB_010_{name}-v02.1-fv01.0.nc"
)
ICE = (
    STORE
    + "/mdl-native-09/native/SEAICE_GLO_SEAICE_L4_REP_OBSERVATIONS_011_009/osisaf_obs-si_glo_phy_sic-north_my_amsr_icdr_P1D-m_202603/2024/03/ice_conc_nh_ease2-250_icdr-v3p0-amsr_202403{day:02d}1200.nc"
)
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
DAYS = range(*CONFIG["days"])
ICE_PERCENT, EVERY_KM, SHORTEST_KM = (
    CONFIG["ice_percent"],
    CONFIG["every_km"],
    CONFIG["shortest_km"],
)


def read(address):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(address, timeout=120) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:  # a day without a file
                return None
            if attempt == 2:
                raise
    return None


def temperatures(raw, day, worst):
    with netCDF4.Dataset("memory", memory=raw) as nc:
        lat, lon = nc["lat"][:].data, nc["lon"][:].data
        rows, columns = (
            np.flatnonzero((lat > SOUTH) & (lat < NORTH)),
            np.flatnonzero((lon > WEST) & (lon < EAST)),
        )
        cut = np.s_[0, rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        kelvin = np.ma.filled(
            nc["adjusted_sea_surface_temperature"][cut].astype(float), np.nan
        )
        quality = np.ma.filled(nc["quality_level"][cut].astype(float), 0)
    lon, lat = np.meshgrid(lon[columns], lat[rows])
    good = (quality >= worst) & np.isfinite(kelvin)
    return pd.DataFrame(
        dict(
            day=day,
            lon=lon[good].round(3),
            lat=lat[good].round(3),
            temp_c=(kelvin[good] - 273.15).round(2),
        )
    )


def ice_and_edge(raw, day):
    with netCDF4.Dataset("memory", memory=raw) as nc:
        lat, lon = nc["lat"][:].data, nc["lon"][:].data
        percent = np.ma.filled(nc["ice_conc"][0].astype(float), np.nan)
    near = (lat > SOUTH - 1) & (lat < NORTH + 1) & (lon > WEST - 1) & (lon < EAST + 1)
    rows, columns = np.flatnonzero(near.any(1)), np.flatnonzero(near.any(0))
    cut = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    lon, lat, percent = lon[cut], lat[cut], percent[cut]
    at = to_km(lon, lat)
    land, frozen = np.isnan(percent), np.nan_to_num(percent) > ICE_PERCENT
    cells = pd.concat(
        pd.DataFrame(
            dict(day=day, kind=kind, lon=lon[here].round(3), lat=lat[here].round(3))
        )
        for kind, here in (("land", land), ("ice", frozen))
    )
    lines = []
    for number, points in enumerate(
        contour_generator(at[..., 0], at[..., 1], np.ma.masked_invalid(percent)).lines(
            ICE_PERCENT
        )
    ):
        along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
        if along[-1] < SHORTEST_KM:
            continue
        steps = np.arange(0, along[-1], EVERY_KM)
        where = to_lonlat(
            np.stack([np.interp(steps, along, points[:, k]) for k in (0, 1)], -1)
        )
        lines.append(
            pd.DataFrame(
                dict(
                    day=day,
                    line=number,
                    lon=where[:, 0].round(4),
                    lat=where[:, 1].round(4),
                )
            )
        )
    return cells, pd.concat(lines) if lines else None


if __name__ == "__main__":
    wanted = [
        (SST.format(band=band, name=band.upper(), day=day))
        for day in DAYS
        for band in ("pmw", "pir")
    ] + [ICE.format(day=day) for day in DAYS]
    with ThreadPoolExecutor(8) as pool:
        raw = dict(zip(wanted, pool.map(read, wanted), strict=True))
    tables = dict(pixels=[], infrared=[], ice=[], edge=[])
    for day in DAYS:  # netCDF4 is not safe in threads
        for table, band, worst in (("pixels", "pmw", 4), ("infrared", "pir", 5)):
            if (
                found := raw[SST.format(band=band, name=band.upper(), day=day)]
            ) is not None:
                tables[table].append(temperatures(found, day, worst))
        cells, line = ice_and_edge(raw[ICE.format(day=day)], day)
        tables["ice"].append(cells)
        tables["edge"].append(line)
    (HERE / "data").mkdir(exist_ok=True)
    for name, parts in tables.items():
        table = pd.concat([part for part in parts if part is not None])
        table.to_csv(
            HERE / f"data/{name}.csv.gz",
            index=False,
            compression=dict(method="gzip", mtime=0),
        )
        print(name, len(table))
