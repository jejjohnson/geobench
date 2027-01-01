r"""Releases of methane with a meter on them: what was let go, in what wind, and who saw
it; and Sentinel-2's pictures of the two test sites. Not a stage: `data.dvc` holds
what it wrote.

    env PYTHONPATH=../../src:../ftm-band-ratios uv run --with openpyxl \
        python fetch_releases.py <folder>

The folder holds clones of the two repositories of the settings, `satellites` and
`aircraft`, at their commits."""

import json
import os
import sys
from pathlib import Path

import fetch_passes
import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
COLUMNS = [
    "test",
    "aircraft",
    "time",
    "rate",
    "wind",
    "height",
    "seen",
    "one",
    "two",
    "told",
]


def anemometer(folder):
    """The wind at 10 m in Casa Grande, second by second."""
    days = [
        pd.read_csv(f, encoding="utf-8-sig")
        for f in sorted((folder / "03_wind_data").glob("*.csv"))
    ]
    wind = pd.concat(days)
    wind.index = pd.to_datetime(wind.datetime)
    return pd.to_numeric(wind.windspeed, errors="coerce").sort_index()


def before(wind, time, seconds):
    """The mean wind over the seconds before a time."""
    return wind.loc[time - pd.Timedelta(seconds=seconds) : time].mean()


def winds(folder):
    """The wind in Casa Grande at the hour of Sentinel-2, on each day with a record."""
    wind, rows = anemometer(folder), []
    for day in np.unique(wind.index.date):
        time = pd.Timestamp(f"{day} {CONFIG['hour']}")
        mean = before(wind, time, CONFIG["average_satellite"])
        if np.isfinite(mean):
            rows.append(dict(day=str(day), wind=mean))
    return pd.DataFrame(rows)


def autumn_2022(folder):
    """Three aircraft over Casa Grande. A pass counts if the gas was steady and the
    operator reported on it. Carbon Mapper threw out passes whose rate it couldn't
    measure, but it says for those too if it saw a plume."""
    wind = anemometer(folder)
    read = lambda name: pd.read_csv(
        folder / f"06_results/overpass_summary/{name}_1_60s_ms_lax_overpasses.csv",
        parse_dates=["overpass_datetime"],
    )
    out = []
    for name, file in (
        ("Insight M", "kairos"),
        ("GHGSat-AV", "ghg"),
        ("Carbon Mapper", "cm"),
    ):
        table = read(file)
        keep = table.stanford_kept & (table.operator_kept | (file == "cm"))
        both = (
            [read(f"kairos_{s}").operator_detected[keep] for s in ("ls23", "ls25")]
            if file == "kairos"
            else [None, None]
        )
        table = table[keep]
        out.append(
            pd.DataFrame(
                dict(
                    test="2022",
                    aircraft=name,
                    time=table.overpass_datetime,
                    rate=table.release_rate_kgh,
                    wind=[
                        before(wind, t, CONFIG["average"])
                        for t in table.overpass_datetime
                    ],
                    height=table.altitude_feet * CONFIG["foot"],
                    seen=table.operator_detected,
                    one=both[0],
                    two=both[1],
                )
            )
        )
    return out


def autumn_2021(folder):
    """GHGSat's aircraft over Ehrenberg. The operator gives a wind only for the plumes
    it saw: `told` says for which passes."""
    table = pd.read_csv(
        folder / "OLD/Controlled_Release_2021_main/matchedDF_GHGSat.csv"
    )
    said = {"TP": True, "FP": True, "FN": False, "TN": False}
    table = table[(table.UnblindingStage == 1) & table.tc_Classification.isin(said)]
    return pd.DataFrame(
        dict(
            test="2021",
            aircraft="GHGSat-AV",
            time=pd.to_datetime(table.Stanford_timestamp).dt.tz_localize(None),
            rate=table.cr_kgh_CH4_mean60,
            seen=table.tc_Classification.map(said),
            told=table.WindSpeed.notna(),
        )
    )


def autumn_2019(folder):
    """Kairos (now Insight M) in California. The rate is of natural gas, counted as if
    it were all methane."""
    table = pd.read_excel(
        folder / "Data/Stanford_Kairos_controlled_release_2019_studyData.xlsx",
        sheet_name="DATA",
        header=1,
    )
    table = table[
        (table.wrong_flight_altitude == 0) & (table.multiple_release_points == 0)
    ]
    day = (
        1000 * CONFIG["cubic_foot"] / CONFIG["hours"]
    )  # kg/h in 1,000 cubic feet a day
    wind = table.sonic_windSpeed_mph.fillna(table.WS_windSpeed_mph)
    return pd.DataFrame(
        dict(
            test="2019",
            aircraft="Kairos",
            time=table.minute,
            rate=table.total_release_mcfd * day,
            wind=wind * CONFIG["mile"],
            seen=table.closest_plume_quantification_mcfdmph.notna(),
        )
    )


def number(x):
    """What a team reported, as a number, or NaN for a word."""
    return pd.to_numeric(x, errors="coerce")


def satellites(one, two):
    """A row for each team and satellite pass: the true rate, the wind, and if the team
    saw gas. `why` is empty if the answer counts, and says why not if it doesn't."""
    a = pd.read_csv(one / "Data/matchedDF_Satellites_230130.csv")
    a = a[a.UnblindingStage == 1]
    words = {"TP": "", "FN": "", "TN": "", "FP": "", "FR": "cloud", "NT": "not taken"}
    first = pd.DataFrame(
        dict(
            test="2021",
            satellite=a.Satellite,
            team=a.Team,
            time=pd.to_datetime(a.Stanford_timestamp).dt.tz_localize(None),
            rate=a.cr_kgh_CH4_mean300,
            wind=a.Wind_MPS_mean300,
            seen=a.tc_Classification.isin(["TP", "FP"]),
            why=a.tc_Classification.map(words),
        )
    )
    b = pd.read_excel(
        two / "00_raw_reports/Satellite_results_consolidated_20230418.xlsx",
        sheet_name="Stage 1",
    )
    time = pd.to_datetime(b["DateTime (UTC)"], errors="coerce")
    rates = pd.read_csv(two / "Satellite_overpasses_with_release_rates_20230404.csv")
    rates["key"] = rates.Satellite + pd.to_datetime(
        rates["DateTime (UTC)"]
    ).dt.strftime("%Y%m%d")
    rate = rates.drop_duplicates("key").set_index("key").ch4_kgh_mean
    wind = anemometer(two)
    short = {"OK": "", "OE": "cloud", "NT": "not taken", "IM": "not taken"}
    second = pd.DataFrame(
        dict(
            test="2022",
            satellite=b.Satellite,
            team=b.Team,
            time=time,
            rate=(b.Satellite + time.dt.strftime("%Y%m%d")).map(rate),
            wind=[
                before(wind, t, CONFIG["average_satellite"]) if pd.notna(t) else np.nan
                for t in time
            ],
            said_wind=number(b.WindSpeed),
            seen=number(b.FacilityEmissionRate).fillna(0) > 0,
            why=b.QC.map(short).fillna("the test itself"),
        )
    )
    return pd.concat([first, second])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    one, two = (folder / k for k in ("satellites", "aircraft"))
    (HERE / "data").mkdir(exist_ok=True)
    releases = pd.concat([*autumn_2022(two), autumn_2021(one), autumn_2019(one)])
    for name in ("seen", "one", "two", "told"):
        releases[name] = releases[name].astype("boolean").astype("Int64")
    releases[COLUMNS].round(3).to_csv(HERE / "data/releases.csv", index=False)
    passes = satellites(one, two)
    passes["seen"] = passes.seen.astype(int)
    passes.sort_values(["test", "satellite", "time", "team"]).round(3).to_csv(
        HERE / "data/satellites.csv", index=False
    )
    winds(two).round(3).to_csv(HERE / "data/winds.csv", index=False)
    os.environ |= {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "3",
    }
    fetch_passes.HERE = HERE
    fetch_passes.CONFIG["places"] = CONFIG["places"]
    for name in CONFIG["places"]:
        fetch_passes.year(name)
    for name in CONFIG["places"]:
        print(name, len(json.loads((HERE / f"data/{name}.json").read_text())))
