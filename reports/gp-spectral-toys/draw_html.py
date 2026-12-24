"""Interactive versions of the maps, drawn from the saved fits: nothing is fitted here.

    pixi run dvc repro reports/gp-spectral-toys/dvc.yaml     # draws what is out of date
    python draw_html.py [target ...]                         # reads the tables and fits/, writes html/

The predictions are those of `draw_maps.py`; the page is that of `geobench.figures.interactive`.
"""

import sys
from math import gamma
from pathlib import Path

import numpy as np
import pandas as pd
from geobench.figures.interactive import colour_scale, write_figure
from draw_maps import (
    KM,
    PACIFIC,
    RINGS,
    SARGASSO,
    STORMS,
    binned,
    blank_other_seas,
    held,
    same,
    surface,
)


HERE = Path(__file__).resolve().parent


def frame(area):
    """The box of the figure and the coasts inside it, on longitudes that run from 0 to 360 or -180 to 180."""
    (west, east), (south, north), _, stretch = area
    gap = np.full((1, 2), np.nan)
    rings = [r + [shift, 0] for r in RINGS for shift in (0, 360)]
    near = [
        r
        for r in rings
        if r[:, 0].max() > west
        and r[:, 0].min() < east
        and r[:, 1].max() > south
        and r[:, 1].min() < north
    ]
    return dict(
        kind="maps",
        box=[west, east, south, north],
        aspect=1 / stretch,
        axes="lonlat",
        columns=1 if east - west > 100 else 3,
        outline=np.concatenate([np.concatenate([r, gap]) for r in near]),
    )


def field(area, values, name):
    return dict(
        kind="field", values=values, x=np.array(area[0]), y=np.array(area[1]), name=name
    )


def dots(table, values, name, labels=None, size=3.4):
    x, y = table["longitude"].to_numpy(), table["latitude"].to_numpy()
    return dict(
        kind="dots",
        x=x,
        y=y,
        values=np.asarray(values, float),
        size=size,
        name=name,
        labels=labels,
        edge=True,
    )


def rmse(miss):
    return np.sqrt(np.mean(np.square(miss)))


def panel(title, line, scale, *layers):
    return dict(title=title, line=line, scale=scale, layers=list(layers))


def three(
    name,
    area,
    step,
    link,
    title,
    note,
    unit,
    cmap,
    seen,
    hidden,
    how,
    line,
    factor=1.0,
    limits=None,
    signs=False,
    missed_unit=None,
    digits=1,
):
    centre, spread = (factor * v for v in surface(name, area, link, step))
    if area is PACIFIC:
        blank_other_seas(centre, spread)
    low, high = limits or np.nanpercentile(
        np.r_[centre.ravel(), seen.value], [0.5, 99.5]
    )
    if signs:
        low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
    miss = hidden.gp - hidden.observed
    reach = np.percentile(np.abs(miss), 97)
    told = [
        f"observed {o:.{digits + 1}f}, predicted {p:.{digits + 1}f}"
        for o, p in zip(hidden.observed, hidden.gp)
    ]
    write_figure(
        HERE / f"html/{name}.html",
        title,
        note,
        **frame(area),
        panels=[
            panel(
                "Prediction",
                f"Dots: {how}, same colours.",
                colour_scale(cmap, low, high, unit, "both" if low else "max"),
                field(area, centre, "predicted"),
                dots(seen, seen.value, "observed"),
            ),
            panel(
                "How unsure the map is",
                "One standard deviation of the predicted value.",
                colour_scale("Purples", 0, np.nanpercentile(spread, 98), unit, "max"),
                field(area, spread, "standard deviation"),
            ),
            panel(
                "Error where the data was hidden",
                f"{line} Typical error (RMSE) {rmse(miss):.{digits}f}.",
                colour_scale(
                    "RdBu_r",
                    -reach,
                    reach,
                    f"predicted minus observed, {missed_unit or unit}",
                ),
                dots(hidden, miss, "error", told, 3.8),
            ),
        ],
    )


def sea_level():
    t = pd.read_csv(HERE / "tracks.csv").dropna(subset="sla_cm")
    seen = binned(t, 0, 1.8, ["sla_cm"], least=4).rename(columns={"sla_cm": "value"})
    hidden = binned(held("sla_gaussian"), 0, 1.8, ["gp", "observed"], least=4)
    three(
        "sla_gaussian",
        PACIFIC,
        0.5,
        same,
        "Sea level above normal in the tropical Pacific, 11 October to 9 December 2015",
        "The 2015 El Niño, seen by the Jason-2 altimeter, with a Gaussian likelihood.",
        "cm",
        "RdBu_r",
        seen,
        hidden,
        "two-month averages along the satellite's passes",
        "Whole passes hidden; a dot is the two-month average at one place.",
        signs=True,
    )


def rain():
    t = pd.read_csv(HERE / "tracks.csv")
    seen = binned(t.drop(columns="satellite_pass"), 6, 4, ["rain"], least=8).rename(
        columns={"rain": "value"}
    )
    hidden = binned(
        held("rain_bernoulli").drop(columns="satellite_pass"),
        6,
        4,
        ["gp", "observed"],
        least=8,
    )
    three(
        "rain_bernoulli",
        PACIFIC,
        0.5,
        lambda f, fit: 1 / (1 + np.exp(-f)),
        "Chance that the radar meets rain, 11 October to 9 December 2015",
        "Rain flags of the Jason-2 altimeter, with a Bernoulli likelihood.",
        "probability",
        "YlGnBu",
        seen,
        hidden,
        "share of rainy readings in boxes of 6° by 4°",
        "Whole passes hidden; a dot is the share of rainy readings in 6° by 4°.",
        limits=(0, 0.25),
        digits=3,
    )


def storms():
    factor = 1e5 / (KM * 1000) ** 2 / 4.5  # births per 100,000 km² and decade
    seen = binned(
        pd.read_csv(HERE / "storms.csv"), 5, 5, ["births", "sea_area"], "sum", least=8
    )
    seen["value"] = factor * seen.births / seen.sea_area
    hidden = binned(held("births_poisson"), 5, 5, ["gp", "observed"], "sum", least=8)
    three(
        "births_poisson",
        STORMS,
        0.5,
        lambda f, fit: np.exp(f),
        "Where tropical storms are born, 1980 to 2024",
        "Births counted in one-degree cells of sea, with a Poisson likelihood.",
        "births per 100,000 km² per decade",
        "YlOrRd",
        seen,
        hidden,
        "observed in 5° boxes",
        "Whole 10° squares hidden; births in a 5° box over 45 years.",
        factor=factor,
        limits=(0, float(seen.value.max())),
        missed_unit="births",
    )


def hottest():
    mean = lambda f, fit: (
        f
        + float(fit["scale"])
        * (gamma(1 - float(fit["shape"])) - 1)
        / float(fit["shape"])
    )
    t = pd.read_csv(HERE / "hottest_sea.csv")
    seen = (
        t.groupby(["longitude", "latitude"]).hottest_c.mean().reset_index(name="value")
    )
    hidden = binned(held("hottest_gev"), 1, 1, ["gp", "observed"])
    three(
        "hottest_gev",
        SARGASSO,
        0.25,
        mean,
        "Hottest day of the year at the sea surface, average of 2005 to 2024",
        "The subtropical Atlantic, with a GEV likelihood. The map shows the mean of the GEV.",
        "°C",
        "inferno",
        seen,
        hidden,
        "observed 20-year averages",
        "Whole 5° squares hidden; a dot is the 20-year average.",
        digits=2,
    )


def bad_readings():
    a, b = (surface(n, PACIFIC, same, 0.5)[0] for n in ("raw_gaussian", "raw_student"))
    blank_other_seas(a, b)
    t = pd.read_csv(HERE / "tracks.csv")
    bad = t[
        (t.raw_passes_checks == 0)
        & t.raw_cm.notna()
        & ((t.raw_cm - t.raw_cm.median()).abs() > 60)
    ]
    ring = dict(
        kind="rings",
        x=bad.longitude.to_numpy(),
        y=bad.latitude.to_numpy(),
        name="bad reading",
        labels=[f"bad reading, {v:.0f} cm" for v in bad.raw_cm],
    )
    reach, pull = (
        np.nanpercentile(np.abs(b), 99.5),
        np.nanpercentile(np.abs(a - b), 99.5),
    )
    scale, line = (
        colour_scale("RdBu_r", -reach, reach, "cm"),
        "Sea level above normal, from single readings that no one has checked.",
    )
    write_figure(
        HERE / "html/raw_student.html",
        "Sea level from unchecked readings: Gaussian or Student-t noise",
        "Single readings of the Jason-2 altimeter, 11 October to 9 December 2015, with the bad ones left in.",
        **frame(PACIFIC),
        panels=[
            panel(
                "Gaussian: bends to the bad readings",
                line,
                scale,
                field(PACIFIC, a, "predicted"),
            ),
            panel(
                "Student-t: ignores them", line, scale, field(PACIFIC, b, "predicted")
            ),
            panel(
                "Gaussian minus Student-t",
                f"Rings: the {len(bad)} unchecked readings more than 60 cm from the middle value.",
                colour_scale("RdBu_r", -pull, pull, "cm"),
                field(PACIFIC, a - b, "difference"),
                ring,
            ),
        ],
    )


DRAW = {
    "sla_gaussian": sea_level,
    "rain_bernoulli": rain,
    "births_poisson": storms,
    "hottest_gev": hottest,
    "raw_student": bad_readings,
}
if __name__ == "__main__":
    for one in sys.argv[1:] or DRAW:
        DRAW[one]()
