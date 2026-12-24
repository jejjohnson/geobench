"""Interactive versions of the figures, drawn from the saved fits: nothing is fitted here.

    pixi run dvc repro reports/gp-state-space-toys/dvc.yaml     # draws what is out of date
    python draw_html.py [target ...]                            # reads series/ and fits/, writes html/

The curves and bands are those of `draw_series.py`, over the whole series and not only the
stretch shown there; the page is that of `geobench.figures.interactive`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from geobench.figures.interactive import write_figure
from draw_series import (
    Z,
    decade_pieces,
    gaussian_band,
    hot_day_band,
    hottest_band,
    series,
)
from saved_fits import load, predict_latent


HERE = Path(__file__).resolve().parent


BAND = "90 % band"


def days(date):
    return ((date - pd.Timestamp(0)) / pd.Timedelta(days=1)).to_numpy()


def day(text):
    return float((pd.Timestamp(text) - pd.Timestamp(0)).days)


def curve(x, low, mid, high, name="prediction"):
    return [
        dict(kind="band", x=x, low=low, high=high, name=BAND),
        line(x, mid, name, "main"),
    ]


def line(x, y, name, style):
    return dict(kind="line", x=x, y=np.asarray(y, float), name=name, style=style)


def points(x, y, which, name, style, **more):
    keep = which & np.isfinite(y)
    return dict(
        kind="points",
        x=x[keep],
        y=np.asarray(y, float)[keep],
        name=name,
        style=style,
        **more,
    )


def panel(title, under, unit, layers, **more):
    return dict(title=title, line=under, unit=unit, layers=layers, **more)


def save(name, title, note, panels, **settings):
    write_figure(
        HERE / f"html/{name}.html",
        title,
        note,
        kind="series",
        panels=panels,
        **settings,
    )


def transport():
    table, date = series("transport")
    fit = load(HERE / "fits/transport.blocks30.0.npz")
    low, mid, high = gaussian_band(fit)
    x, y, hidden = days(date), table["y"].to_numpy(), fit["hidden"]
    first = np.flatnonzero(hidden & (date >= "2008-01-01").to_numpy())[
        0
    ]  # the first hidden block after 2008
    smooth = pd.Series(mid).rolling(365, center=True, min_periods=200).mean()
    known = np.isfinite(y) & ~hidden
    straight = np.where(known, np.nan, np.interp(x, x[known], y[known]))
    ends = ~known & (
        np.roll(known, 1) | np.roll(known, -1)
    )  # carry the line to the readings at both ends
    for step in (-1, 1):
        at = np.flatnonzero(ends) + step
        at = at[(at >= 0) & (at < len(x))]
        straight[at] = np.where(known[at], y[at], straight[at])
    save(
        "transport",
        "Transport of the Florida Current, with a Gaussian likelihood",
        "Thirty-day blocks were hidden, a tenth of the measured days. The band holds nine new readings in ten.",
        [
            panel(
                "Forty years",
                "Daily readings in Sv, and the prediction averaged over a year. Click or drag to move the view below.",
                "Sv",
                [
                    line(x, y, "reading", "raw"),
                    line(x, smooth, "prediction, yearly average", "main"),
                ],
                window=1,
            ),
            panel(
                "Up close",
                "Transport in Sv. It opens on one hidden month.",
                "Sv",
                [
                    *curve(x, low, mid, high),
                    line(x, straight, "straight line", "rival"),
                    points(x, y, ~hidden, "seen", "seen"),
                    points(x, y, hidden, "hidden", "hidden"),
                ],
                start=[x[first - 75], x[first + 87]],
            ),
        ],
        dates=True,
    )


def co2():
    table, date = series("co2")
    fit = load(HERE / "fits/co2.future.0.npz")
    x, y, hidden = days(date), table["y"].to_numpy(), fit["hidden"]
    layers = [
        *curve(x, *gaussian_band(fit)),
        points(x, y, ~hidden, "seen", "seen"),
        points(x, y, hidden, "hidden", "hidden"),
    ]
    save(
        "co2",
        "Carbon dioxide at Mauna Loa, with a Gaussian likelihood",
        "Fitted to the readings up to 1989 and carried on to 2001. The band holds nine new readings in ten.",
        [
            panel(
                "The whole record",
                "CO₂ in ppm. Click or drag to move the view below.",
                "ppm",
                layers,
                window=1,
            ),
            panel(
                "Up close",
                "CO₂ in ppm. It opens on the last six years.",
                "ppm",
                layers,
                start=[day("1996-01-01"), day("2002-01-01")],
            ),
        ],
        dates=True,
    )


def wet_day():
    table, date = series("wet_day")
    fit = load(HERE / "fits/wet_day.blocks10.0.npz")
    p = lambda f: 1 / (1 + np.exp(-f))
    f, s = fit["latent_mean"], np.sqrt(fit["latent_variance"])
    x, y, hidden = days(date), table["y"].to_numpy(), fit["hidden"]
    month = date.dt.month.to_numpy()
    share = np.array([np.nanmean(y[(month == m) & ~hidden]) for m in range(1, 13)])
    layers = [
        *curve(x, p(f - Z * s), p(f), p(f + Z * s), "chance of rain"),
        line(x, share[month - 1], "the month's share of wet days", "rival"),
        points(x, y, ~hidden, "seen", "seen", ticks=True),
        points(x, y, hidden, "hidden", "hidden", ticks=True),
    ]
    axis = dict(limits=[-0.06, 1.06], ticks=[[0, "dry 0"], [0.5, "0.5"], [1, "wet 1"]])
    first = np.flatnonzero(hidden & (date >= "2010-01-20").to_numpy())[0]
    save(
        "wet_day",
        "Chance of 1 mm of rain or more in a day, with a Bernoulli likelihood",
        "Ten-day blocks were hidden, a tenth of the measured days. The band holds nine curves in ten.",
        [
            panel(
                "Two years",
                "Zoom out for the whole record.",
                "",
                layers,
                start=[day("2009-10-01"), day("2011-10-01")],
                **axis,
            ),
            panel(
                "Up close",
                "It opens on hidden blocks.",
                "",
                layers,
                start=[x[first - 45], x[first + 54]],
                **axis,
            ),
        ],
        dates=True,
    )


def yearly(case, link, title, note, unit, under, output=None):
    table, _ = series(case)
    x, y = table["t"].to_numpy(float), table["y"].to_numpy(float)
    whole = load(HERE / f"fits/{case}.all.0.npz")
    fine = np.linspace(x[0], x[-1], 1500)
    mean, var = predict_latent(whole, fine, output)
    pieces = []

    def piece(t, m, v, fit):
        pieces.append(np.column_stack([t, *link(m, np.sqrt(v), fit)]))
        pieces.append(
            np.array([[t[-1], np.nan, np.nan, np.nan]])
        )  # a break between decades

    decade_pieces(case, piece, output)
    everyone = np.ones(len(x), bool)
    save(
        case,
        title,
        note,
        [
            panel(
                "Fitted to every year",
                under,
                unit,
                [
                    *curve(fine, *link(mean, np.sqrt(var), whole)),
                    points(x, y, everyone, "seen", "seen"),
                ],
            ),
            panel(
                "Each decade hidden in turn",
                under,
                unit,
                [
                    *curve(*np.concatenate(pieces).T),
                    points(x, y, x < 2020, "hidden", "hidden"),
                ],
            ),
        ],
        linked=True,
        columns=2,
    )


def hot_days():
    yearly(
        "hot_days",
        hot_day_band,
        "Days at 35 °C or more in each year, with a Poisson likelihood",
        "The line is the slow part of the model. The band adds the jump of a single year, and holds nine new counts in ten.",
        "days a year",
        "Days a year.",
        output=[1, 0, 0],
    )


def hottest():
    yearly(
        "hottest",
        hottest_band,
        "Hottest reading of each year, with a GEV likelihood",
        "The line is the mean of the GEV. The band holds nine new readings in ten.",
        "°C",
        "Highest temperature of the year, in °C.",
    )


def heavy_rain():
    table, _ = series("heavy_rain")
    fit = load(HERE / "fits/heavy_rain.all.0.npz")
    t, y = table["t"].to_numpy(float), table["y"].to_numpy(float)
    fine = np.linspace(t[0], t[-1], 10 * len(t))
    m, v = predict_latent(fit, fine)
    s = np.sqrt(v)
    save(
        "heavy_rain",
        "Days of 10 mm of rain or more in each month, with a Poisson likelihood",
        "Fitted to every month. The band holds nine rates in ten, not nine counts.",
        [
            panel(
                "Days a month",
                "It opens on five years. Zoom out for the whole record.",
                "days a month",
                [
                    *curve(
                        fine,
                        np.exp(m - Z * s),
                        np.exp(m),
                        np.exp(m + Z * s),
                        "rate a month",
                    ),
                    points(t, y, np.ones(len(t), bool), "seen", "seen"),
                ],
                start=[2010, 2015],
            )
        ],
    )


def station_gap():
    table, date = series("station_gap")
    x, y, wrong = days(date), table["y"].to_numpy(), table["wrong_date"].to_numpy(bool)
    clean = load(HERE / "fits/gap_clean.all.0.npz")["latent_mean"]
    panels = []
    for case, title in (
        (
            "gap_gaussian_fixed",
            "Gaussian likelihood: the curve follows the wrong dates",
        ),
        ("gap_student_ep", "Student-t likelihood with EP"),
    ):
        fit = load(HERE / f"fits/{case}.all.0.npz")
        m, s = fit["latent_mean"], np.sqrt(fit["latent_variance"])
        panels.append(
            panel(
                title,
                "Station minus its neighbours, in °C.",
                "°C",
                [
                    *curve(x, m - Z * s, m, m + Z * s, "curve"),
                    line(x, clean, "curve with the wrong days removed", "rival"),
                    points(x, y, ~wrong, "reading", "seen"),
                    points(x, y, wrong, "reading with a wrong date", "hidden"),
                ],
                start=[day("2015-07-01"), day("2017-01-01")],
            )
        )
    save(
        "station_gap",
        "A station with wrong dates: Gaussian or Student-t noise",
        "Some dates of 2016 have day and month swapped. The band holds nine curves in ten.",
        panels,
        dates=True,
        linked=True,
    )


DRAW = dict(
    transport=transport,
    co2=co2,
    wet_day=wet_day,
    hot_days=hot_days,
    heavy_rain=heavy_rain,
    hottest=hottest,
    station_gap=station_gap,
)
if __name__ == "__main__":
    for one in sys.argv[1:] or DRAW:
        DRAW[one]()
