"""Smooth curves of every series with their bands and hidden points, from the saved fits.

    python draw_series.py            # reads series/ and fits/, writes figures/

Nothing is fitted here. Needs numpy, scipy, pandas and matplotlib. In each figure the line
is the prediction, the band holds nine new readings in ten (or, where the axis is a
chance, a rate or a level, nine in ten curves), grey dots were seen by the fit and
orange dots were hidden from it.
"""

import sys
from math import gamma
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geobench.figures.compact import save_compact_png

from saved_fits import load, predict_latent

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
BLUE, ORANGE, AQUA, INK, GREY, RULE = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#191919",
    "#666666",
    "#e4e4e4",
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": RULE,
        "axes.labelcolor": GREY,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": RULE,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK,
    }
)
Z = 1.645


def series(name):
    table = pd.read_csv(HERE / "series" / f"{name}.csv")
    return table, pd.to_datetime(table["date"].astype(str))


def band(
    ax, x, low, mid, high, colour=BLUE, label="prediction", band_label="90 % band"
):
    ax.fill_between(
        x, low, high, color=colour, alpha=0.18, linewidth=0, label=band_label
    )
    ax.plot(x, mid, color=colour, linewidth=1.8, label=label)


def dots(ax, x, y, hidden, seen_size=9):
    ax.scatter(
        x[~hidden],
        y[~hidden],
        s=seen_size,
        color="#8c8c8c",
        linewidths=0,
        label="seen",
        zorder=3,
    )
    ax.scatter(
        x[hidden],
        y[hidden],
        s=30,
        color=ORANGE,
        edgecolors="white",
        linewidths=0.8,
        label="hidden",
        zorder=4,
    )


def save(fig, name):
    save_compact_png(fig, OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def legend_above(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels)
    )


def gaussian_band(fit):
    spread = np.sqrt(fit["latent_variance"] + float(fit["scale"]) ** 2)
    return (
        fit["latent_mean"] - Z * spread,
        fit["latent_mean"],
        fit["latent_mean"] + Z * spread,
    )


def transport():
    table, date = series("transport")
    fit = load(HERE / "fits" / "transport.blocks30.0.npz")
    low, mid, high = gaussian_band(fit)
    hidden, y = fit["hidden"], table["y"].to_numpy()
    first = np.flatnonzero(hidden & (date >= "2008-01-01").to_numpy())[
        0
    ]  # the first hidden block after 2008
    near = slice(first - 75, first + 88)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), layout="constrained")
    axes[0].plot(date, y, color="#8c8c8c", linewidth=0.4)
    smooth = pd.Series(mid).rolling(365, center=True, min_periods=200).mean()
    axes[0].plot(date, smooth, color=BLUE, linewidth=2)
    axes[0].set(
        title="Forty years: daily readings, and the prediction averaged over a year",
        ylabel="transport (Sv)",
    )
    band(axes[1], date[near], low[near], mid[near], high[near])
    dots(axes[1], date[near], y[near], hidden[near])
    known = np.isfinite(y) & ~hidden
    x = np.arange(len(y))
    line = np.interp(x, x[known], y[known])
    gap = slice(first - 1, first + 31)
    axes[1].plot(
        date[gap],
        line[gap],
        color=INK,
        linewidth=1.2,
        linestyle=(0, (4, 3)),
        label="straight line",
    )
    axes[1].set(title="Up close: thirty hidden days", ylabel="transport (Sv)")
    axes[1].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    save(fig, "transport")


def co2():
    table, date = series("co2")
    fit = load(HERE / "fits" / "co2.future.0.npz")
    low, mid, high = gaussian_band(fit)
    y, hidden = table["y"].to_numpy(), fit["hidden"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 3.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    for ax, start, end in (
        (axes[0], "1958", "2002"),
        (axes[1], "1996-01-01", "2002-01-01"),
    ):
        w = ((date >= start) & (date < end)).to_numpy()
        band(ax, date[w], low[w], mid[w], high[w])
        ax.scatter(
            date[w & ~hidden],
            y[w & ~hidden],
            s=3,
            color="#8c8c8c",
            linewidths=0,
            label="seen",
            zorder=3,
        )
        ax.scatter(
            date[w & hidden],
            y[w & hidden],
            s=6 if ax is axes[1] else 2,
            color=ORANGE,
            linewidths=0,
            label="hidden",
            zorder=4,
        )
        ax.set_ylabel("CO₂ (ppm)")
    axes[0].set_title("Fitted to 1989, carried on to 2001")
    axes[1].set_title("Up close: the last six years")
    axes[0].legend(loc="upper left", markerscale=3)
    save(fig, "co2")


def wet_day():
    table, date = series("wet_day")
    fit = load(HERE / "fits" / "wet_day.blocks10.0.npz")
    p = lambda f: 1 / (1 + np.exp(-f))
    f, s = fit["latent_mean"], np.sqrt(fit["latent_variance"])
    y, hidden = table["y"].to_numpy(), fit["hidden"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), layout="constrained")
    month = date.dt.month.to_numpy()
    share = np.array([np.nanmean(y[(month == m) & ~hidden]) for m in range(1, 13)])
    first = np.flatnonzero(hidden & (date >= "2010-01-20").to_numpy())[0]
    for ax, w, title in (
        (
            axes[0],
            ((date >= "2009-10-01") & (date < "2011-10-01")).to_numpy(),
            "Two years",
        ),
        (
            axes[1],
            (np.arange(len(y)) >= first - 45) & (np.arange(len(y)) < first + 55),
            "Up close: ten-day blocks hidden",
        ),
    ):
        band(
            ax,
            date[w],
            p(f - Z * s)[w],
            p(f)[w],
            p(f + Z * s)[w],
            label="chance of rain",
        )
        ax.plot(
            date[w],
            share[month - 1][w],
            color=INK,
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            label="the month's share of wet days",
        )
        lift = np.where(y == 1, 1.0, 0.0)
        for k, c, l in (
            (w & ~hidden, "#8c8c8c", "seen"),
            (w & hidden, ORANGE, "hidden"),
        ):
            k = k & np.isfinite(y)
            ax.scatter(
                date[k],
                lift[k],
                marker="|",
                s=60,
                color=c,
                linewidths=1.2,
                label=l,
                zorder=4,
                clip_on=False,
            )
        ax.set(
            title=title,
            ylabel="chance of 1 mm or more",
            ylim=(-0.03, 1.03),
            yticks=[0, 0.5, 1],
        )
        ax.set_yticklabels(["dry  0", "0.5", "wet  1"])
    axes[1].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    save(fig, "wet_day")


def decade_pieces(case, inside, output):
    """One smooth curve per hidden decade, drawn over that decade only."""
    for path in sorted((HERE / "fits").glob(f"{case}.decades.*.npz")):
        fit = load(path)
        if not fit["hidden"].any():
            continue
        t = fit["times"][fit["hidden"]]
        fine = np.linspace(t[0] - 0.5, t[-1] + 0.5, 120)
        inside(fine, *predict_latent(fit, fine, output), fit)


def yearly(case, link, ylabel, title, output=None):
    table, _ = series(case)
    x, y = table["t"].to_numpy(), table["y"].to_numpy()
    whole = load(HERE / "fits" / f"{case}.all.0.npz")
    fine = np.linspace(x[0], x[-1], 1500)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
    mean, var = predict_latent(whole, fine, output)
    low, mid, high = link(mean, np.sqrt(var), whole)
    band(axes[0], fine, low, mid, high)
    axes[0].scatter(x, y, s=18, color="#8c8c8c", linewidths=0, label="seen", zorder=3)
    axes[0].set_title(title)

    first = [True]

    def piece(t, m, v, fit):
        low, mid, high = link(m, np.sqrt(v), fit)
        label = (
            dict(label="prediction", band_label="90 % band")
            if first[0]
            else dict(label="_", band_label="_")
        )
        band(axes[1], t, low, mid, high, **label)
        axes[1].axvline(t[0], color=RULE, linewidth=0.8)
        first[0] = False

    decade_pieces(case, piece, output)
    axes[1].scatter(
        x[x < 2020],
        y[x < 2020],
        s=26,
        color=ORANGE,
        edgecolors="white",
        linewidths=0.7,
        label="hidden",
        zorder=4,
    )
    axes[1].set_title("Each decade hidden in turn")
    for ax in axes:
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left")
    return fig, axes


def hot_day_band(m, s, fit):
    # nine new counts in ten: the Poisson spread on top of the spread of the rate
    rng = np.random.default_rng(0)
    s = np.sqrt(s**2 + fit["P_inf"][2, 2])  # the change from one year to the next
    draws = rng.poisson(np.exp(m + s * rng.standard_normal((4000, 1))).clip(max=1e4))
    low, high = np.quantile(draws, [0.05, 0.95], axis=0)
    smooth = lambda q: (
        pd.Series(q).rolling(9, center=True, min_periods=1).mean().to_numpy()
    )
    return smooth(low), np.exp(m), smooth(high)


def hot_days():
    # the line is the slow part of the kernel; the band adds the jump of a single year
    fig, axes = yearly(
        "hot_days",
        hot_day_band,
        "days at 35 °C or more",
        "Fitted to every year",
        output=[1, 0, 0],
    )
    axes[0].set_ylim(0, 100)
    save(fig, "hot_days")


def hottest_band(m, s, fit):
    xi, scale = float(fit["shape"]), float(fit["scale"])
    rng = np.random.default_rng(0)
    g = (-np.log(rng.uniform(size=(4000, 1)))) ** (-xi)
    draws = m + s * rng.standard_normal((4000, 1)) + scale * (g - 1) / xi
    low, high = np.quantile(draws, [0.05, 0.95], axis=0)
    return low, m + scale * (gamma(1 - xi) - 1) / xi, high


def hottest():
    fig, _ = yearly(
        "hottest",
        hottest_band,
        "hottest reading of the year (°C)",
        "Fitted to every year",
    )
    save(fig, "hottest")


def heavy_rain():
    table, date = series("heavy_rain")
    fit = load(HERE / "fits" / "heavy_rain.all.0.npz")
    y = table["y"].to_numpy()
    fine = np.linspace(2010, 2015, 900)
    m, v = predict_latent(fit, fine)
    s = np.sqrt(v)
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    band(
        ax, fine, np.exp(m - Z * s), np.exp(m), np.exp(m + Z * s), label="rate a month"
    )
    w = (table["t"] >= 2010) & (table["t"] < 2015)
    ax.scatter(
        table["t"][w], y[w], s=20, color="#8c8c8c", linewidths=0, label="seen", zorder=3
    )
    ax.set(
        title="Days of 10 mm or more in each month",
        ylabel="days a month",
        ylim=(-0.2, 6.4),
    )
    ax.legend(ncol=3, loc="upper left")
    save(fig, "heavy_rain")


def station_gap():
    table, date = series("station_gap")
    y, wrong = table["y"].to_numpy(), table["wrong_date"].to_numpy(bool)
    w = ((date >= "2015-07-01") & (date < "2017-01-01")).to_numpy()
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 6), layout="constrained", sharex=True, sharey=True
    )
    for ax, case, colour, title in (
        (
            axes[0],
            "gap_gaussian_fixed",
            BLUE,
            "Gaussian likelihood: the curve follows the wrong dates",
        ),
        (axes[1], "gap_student_ep", BLUE, "Student-t likelihood with EP"),
    ):
        fit, clean = (
            load(HERE / "fits" / f"{case}.all.0.npz"),
            load(HERE / "fits" / "gap_clean.all.0.npz"),
        )
        m, s = fit["latent_mean"], np.sqrt(fit["latent_variance"])
        band(ax, date[w], (m - Z * s)[w], m[w], (m + Z * s)[w], colour, "curve")
        ax.plot(
            date[w],
            clean["latent_mean"][w],
            color=INK,
            linewidth=1.2,
            linestyle=(0, (4, 3)),
            label="curve with the wrong days removed",
        )
        ax.scatter(
            date[w & ~wrong],
            y[w & ~wrong],
            s=7,
            color="#8c8c8c",
            linewidths=0,
            label="reading",
            zorder=3,
        )
        ax.scatter(
            date[w & wrong],
            y[w & wrong],
            s=30,
            color=ORANGE,
            edgecolors="white",
            linewidths=0.8,
            label="reading with a wrong date",
            zorder=4,
        )
        ax.set(title=title, ylabel="station minus neighbours (°C)")
    axes[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    save(fig, "station_gap")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or [
        "transport",
        "co2",
        "wet_day",
        "hot_days",
        "heavy_rain",
        "hottest",
        "station_gap",
    ]:
        globals()[name]()
        print(name, flush=True)
