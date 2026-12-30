"""The figures of the Spectral page, from the saved fits: the tropical Pacific in the El Niño of 2015.

    pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml:spectral

Sea level is a sum of 36 by 22 waves with a Matérn-5/2 spectrum. Lengths are in 1,000 km. Nothing is
fitted here: the maps and the scores are worked out at settings that a fit saved.
"""

import numpy as np
import pandas as pd
from figures import (
    REPORTS,
    chance,
    co2_figure,
    density,
    either_way,
    fit,
    heat,
    panel,
    rain,
    rounded,
    save,
    save_chart,
    saved_fits,
    spread,
)
from geobench.figures.interactive import read_figure
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit, gamma
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PAGE = "spectral"
TOYS = REPORTS / "gp-spectral-toys"
toys = saved_fits("gp-spectral-toys")

TRACKS = pd.read_csv(TOYS / "tracks.csv")
XY = TRACKS[["x_1000km", "y_1000km"]].to_numpy()
LEVEL, RAIN = TRACKS["sla_cm"].to_numpy(), TRACKS["rain"].to_numpy(float)
MU, SD = np.nanmean(LEVEL), np.nanstd(LEVEL)  # the fits are of standardised sea level
WINDOW = np.abs(XY[:, 0]) <= 2
WHOLE = CONFIG["whole"]
NARROW = CONFIG["narrow"]  # the window's box

EAST, NORTH = np.arange(*CONFIG["east"]), np.arange(*CONFIG["north"])
MESH = np.meshgrid(EAST, NORTH)
PLACES = np.stack([m.ravel() for m in MESH], 1)


def longitude(x):
    return (np.asarray(x) + 22.96073506) / 0.11119


def latitude(y):
    return np.asarray(y) / 0.11119


def waves(places, box):
    """A constant and the waves of a box, no kernel in them, (P, 1 + M)."""
    return np.hstack(
        [
            np.ones((len(places), 1)),
            toys.basis(places, box["sizes"], box["half_widths"]),
        ]
    )


def amplitudes(settings, box):
    """The prior standard deviation of each weight, for (offset variance, variance, east, north, ...)."""
    offset, variance, east, north = settings[:4]
    spectrum = toys.density(box | dict(variance=variance, lengthscales=(east, north)))
    return np.sqrt(np.concatenate([[offset], spectrum]))


def solve(settings, box, gram, moment):
    """The Cholesky factor of I + S Φᵀ Φ S / s², and the mean of the whitened weights."""
    s, noise = amplitudes(settings, box), settings[4]
    factor = np.linalg.cholesky(np.eye(len(s)) + s[:, None] * gram * s / noise)
    return s, factor, cho_solve((factor, True), s * moment / noise)


def sea_level_map():
    """Averaged over 20 draws of full-rank VI: mean and standard deviation, cm."""
    seen = ~np.isnan(LEVEL)
    phi, y = waves(XY[seen], WHOLE), (LEVEL[seen] - MU) / SD
    gram, moment, there = phi.T @ phi, phi.T @ y, waves(PLACES, WHOLE)
    means, variances = [], []
    for settings in fit("spectral/g_full")["fr"][::200]:
        s, factor, w = solve(settings, WHOLE, gram, moment)
        means.append(there @ (s * w))
        variances.append(
            (solve_triangular(factor, (there * s).T, lower=True) ** 2).sum(0)
        )
    spread_of_draws = np.var(means, axis=0)
    return np.mean(means, axis=0) * SD + MU, np.sqrt(
        np.mean(variances, axis=0) + spread_of_draws
    ) * SD


def one_kernel(name, places):
    """GeoBench's own fit, with one best kernel: the fit, and the mean and variance of its field."""
    saved = toys.load(TOYS / f"fits/{name}.all.0.npz")
    return saved, *toys.predict_latent(saved, places)


def field(values, name):
    ends = dict(
        x=longitude(EAST[[0, -1]]).tolist(), y=latitude(NORTH[[0, -1]]).tolist()
    )
    return dict(
        kind="field", values=np.reshape(values, MESH[0].shape), name=name, **ends
    )


def places():
    """One dot per place: the same pass comes back every ten days."""
    key = TRACKS["satellite_pass"] * 1000 + np.round(
        (TRACKS["latitude"] + 20) / 1.0667
    ).astype(int)
    table = TRACKS.groupby(key).agg(
        x=("longitude", "mean"), y=("latitude", "mean"), level=("sla_cm", "mean"), rain=("rain", "max"), raw=("raw_cm", "mean"),
        readings=("cycle", "size"), failed=("raw_passes_checks", lambda v: int((v == 0).sum())),
    )  # fmt: skip
    table["x"] = np.where(table["x"] < 100, table["x"] + 360, table["x"])
    return table


def dots(table, column, labels=None):
    keep = table[column].notna()
    shown = table[keep]
    labels = None if labels is None else [text for text, k in zip(labels, keep) if k]
    return dict(
        kind="dots",
        x=shown["x"].to_numpy(),
        y=shown["y"].to_numpy(),
        values=shown[column].to_numpy(float),
        size=2.3,
        name="observed",
        labels=labels,
    )


def pacific():
    plain = dict(
        kind="maps",
        box=[130.0, 285.0, -20.0, 20.0],
        aspect=1.0,
        axes="lonlat",
        columns=1,
    )
    base = plain | dict(outline=read_figure(TOYS / "html/sla_gaussian.html")["outline"])
    cm = either_way(35, "cm")

    table = places()
    failed = table[table["failed"] > 0]
    window = dict(kind="box", edges=[*longitude([-2.0, 2.0]).tolist(), -19.9, 19.9])
    ring = dict(
        kind="rings",
        x=failed["x"].to_numpy(),
        y=failed["y"].to_numpy(),
        name="failed",
        small=1,
    )
    told = [
        f"{b} of {n} readings failed the check" if b else f"{n} readings"
        for b, n in zip(table["failed"], table["readings"])
    ]
    save(
        PAGE,
        "pa-data",
        "What the satellite read over the tropical Pacific",
        base
        | dict(
            panels=[
                panel("Sea level above normal", dots(table, "level"), window, scale=cm),
                panel(
                    "Rain seen by the same satellite",
                    dots(table, "rain"),
                    window,
                    scale=rain(0, 1, "1 = rain on at least one visit, 0 = always dry"),
                ),
                panel(
                    "The raw readings, before any quality check",
                    dots(table, "raw", told),
                    ring,
                    window,
                    scale=cm,
                ),
            ]
        ),
    )

    def wave(a, b):
        parts = [
            np.sin(k * np.pi * (m + half) / (2 * half))
            for k, m, half in zip((a, b), MESH, WHOLE["half_widths"])
        ]
        return field(parts[0] * parts[1], "wave")

    unit = either_way(1, "", "neither")
    save(
        PAGE,
        "waves",
        "Three of the 792 waves",
        plain
        | dict(
            panels=[
                panel("The longest wave, (1, 1)", wave(1, 1), scale=unit),
                panel("A middle one, (6, 4)", wave(6, 4), scale=unit),
                panel("The shortest one we keep, (36, 22)", wave(36, 22), scale=unit),
            ]
        ),
    )

    mean, sd = sea_level_map()
    save(
        PAGE,
        "pa-sla",
        "Sea level, averaged over 20 draws of full-rank VI",
        base
        | dict(
            panels=[
                panel(
                    "Predicted sea level above normal",
                    field(mean, "predicted"),
                    scale=cm,
                ),
                panel(
                    "How unsure it is (one standard deviation)",
                    field(sd, "standard deviation"),
                    scale=spread(5, "cm"),
                ),
            ]
        ),
    )

    _, centre, variance = one_kernel("rain_bernoulli", PLACES)
    save(
        PAGE,
        "pa-rain",
        "Chance of rain, at the best kernel",
        base
        | dict(
            panels=[
                panel(
                    "Chance of rain in one reading",
                    field(chance(centre, variance, 20), "predicted"),
                    scale=rain(0, 0.2, "chance", "max"),
                ),
            ]
        ),
    )

    student, gaussian = (
        one_kernel(f"raw_{k}", PLACES)[1] for k in ("student", "gaussian")
    )
    save(
        PAGE,
        "pa-raw",
        "Sea level from readings nobody checked, at the best kernel",
        base
        | dict(
            panels=[
                panel(
                    "Sea level from the raw readings (Student-t)",
                    field(student, "predicted"),
                    scale=cm,
                ),
                panel(
                    "What Gaussian noise does to that map",
                    field(gaussian - student, "Gaussian minus Student-t"),
                    scale=either_way(15, "cm"),
                ),
            ]
        ),
    )


def coast(west, east, south, north):
    """The coastlines that reach into a box, each clipped 3 degrees outside it."""
    rings, pieces = np.load(TOYS / "land.npz")["rings"], []
    for ring in np.split(rings, np.flatnonzero(np.isnan(rings).any(1))):
        ring = ring[~np.isnan(ring).any(1)]
        for turn in (0, 360, -360):
            moved = ring + [turn, 0]
            if (
                len(ring) < 4
                or (moved.max(0) < [west, south]).any()
                or (moved.min(0) > [east, north]).any()
            ):
                continue
            pieces += [
                np.clip(moved, [west - 3, south - 3], [east + 3, north + 3]),
                [[np.nan, np.nan]],
            ]
    return np.concatenate(pieces)


def cells(table, values, name):
    """Cells of one degree."""
    x, y = table["longitude"].to_numpy(), table["latitude"].to_numpy()
    shape = (round(np.ptp(y)) + 1, round(np.ptp(x)) + 1)
    grid = np.full(shape, np.nan)
    grid[np.round(y - y.min()).astype(int), np.round(x - x.min()).astype(int)] = values
    ends = dict(x=[float(x.min()), float(x.max())], y=[float(y.min()), float(y.max())])
    return dict(kind="field", cells=True, values=grid, name=name, **ends)


def storms_and_heat():
    storms = pd.read_csv(TOYS / "storms.csv")
    _, mean, variance = one_kernel(
        "births_poisson", storms[["x_1000km", "y_1000km"]].to_numpy()
    )
    asia = dict(
        kind="maps",
        box=[100.0, 180.0, 0.0, 35.0],
        aspect=1.05,
        axes="lonlat",
        columns=2,
        outline=coast(100, 180, 0, 35),
    )
    save(
        PAGE,
        "pa-storms",
        "Where tropical storms are born, at the best kernel",
        asia
        | dict(
            panels=[
                panel(
                    "Tropical storms born, 1980 to 2024",
                    cells(storms, storms["births"], "storms"),
                    scale=rain(0, 6, "storms", "max"),
                ),
                panel(
                    "Expected number per cell (Poisson)",
                    cells(storms, np.exp(mean + variance / 2), "expected"),
                    scale=rain(0, 2.4, "storms"),
                ),
            ]
        ),
    )

    table = (
        pd.read_csv(TOYS / "hottest_sea.csv")
        .groupby(["longitude", "latitude"], as_index=False)
        .mean()
    )
    saved, location, _ = one_kernel(
        "hottest_gev", table[["x_1000km", "y_1000km"]].to_numpy()
    )
    shape = float(saved["shape"])
    law_mean = location + float(saved["scale"]) * (gamma(1 - shape) - 1) / shape
    box = [-74.4, -46.4, 19.6, 35.6]
    atlantic = dict(
        kind="maps", box=box, aspect=1.13, axes="lonlat", columns=2, outline=coast(*box)
    )
    save(
        PAGE,
        "pa-hot",
        "The hottest sea of the year, at the best kernel",
        atlantic
        | dict(
            panels=[
                panel(
                    "Mean of the hottest day of the year",
                    cells(table, table["hottest_c"], "observed"),
                    scale=heat(27.5, 30.5),
                ),
                panel(
                    "The same from the model (GEV)",
                    cells(table, law_mean, "expected"),
                    scale=heat(27.5, 30.5),
                ),
            ]
        ),
    )


def score(settings, box, phi, y):
    """log p(y | settings) with the kernel cut to the waves of a box."""
    s, factor, w = solve(settings, box, phi.T @ phi, phi.T @ y)
    noise = settings[4]
    fit_term = (y @ y - (phi @ (s * w)) @ y) / noise
    return (
        -0.5 * fit_term
        - np.log(np.diag(factor)).sum()
        - 0.5 * len(y) * np.log(2 * np.pi * noise)
    )


def exact_kernel(settings, xy):
    """The Matérn-5/2 itself, and the variance of the offset."""
    offset, variance, east, north = settings[:4]
    scaled = xy / [east, north]
    squares = (scaled**2).sum(1)
    r = np.sqrt(5 * np.maximum(squares[:, None] + squares - 2 * scaled @ scaled.T, 0))
    return variance * (1 + r + r**2 / 3) * np.exp(-r) + offset


def exact_score(settings, xy, y):
    """The same score with the exact kernel."""
    factor = np.linalg.cholesky(
        exact_kernel(settings, xy) + settings[4] * np.eye(len(y))
    )
    half = solve_triangular(factor, y, lower=True)
    return (
        -0.5 * half @ half
        - np.log(np.diag(factor)).sum()
        - 0.5 * len(y) * np.log(2 * np.pi)
    )


def laplace_score(phi, y):
    """Laplace's log p(y) for yes or no, with whitened features."""
    w = np.zeros(phi.shape[1])
    for _ in range(50):
        p = expit(phi @ w)
        hessian = np.eye(len(w)) + phi.T @ (phi * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, phi.T @ (y - p) - w)
        w = w + step
        if np.abs(step).max() < 1e-8:
            break
    f = phi @ w
    p = expit(f)
    hessian = np.eye(len(w)) + phi.T @ (phi * (p * (1 - p))[:, None])
    return (
        (y * f - np.logaddexp(0, f)).sum()
        - 0.5 * w @ w
        - 0.5 * np.linalg.slogdet(hessian)[1]
    )


RAIN_SETTINGS = CONFIG["rain_settings"]  # plain round settings, not a fit


def scores_by_size():
    """How far the score with M waves is from the exact one, in nats: [M, sea level, rain]."""
    best, seen = fit("spectral/g_win")["ml"], WINDOW & ~np.isnan(LEVEL)
    y = (LEVEL[seen] - MU) / SD
    exact, rows = exact_score(best, XY[seen], y), []
    kernel = exact_kernel(RAIN_SETTINGS, XY[WINDOW])
    exact_rain = laplace_score(
        np.linalg.cholesky(kernel + 1e-8 * np.eye(len(kernel))), RAIN[WINDOW]
    )
    for sizes in (
        (3, 6),
        (4, 8),
        (5, 10),
        (6, 12),
        (8, 16),
        (9, 18),
        (11, 22),
        (14, 28),
        (18, 35),
        (22, 44),
    ):
        box = NARROW | dict(sizes=sizes)
        level = score(best, box, waves(XY[seen], box), y) - exact
        wet = (
            laplace_score(
                waves(XY[WINDOW], box) * amplitudes(RAIN_SETTINGS, box), RAIN[WINDOW]
            )
            - exact_rain
        )
        rows.append([sizes[0] * sizes[1], round(float(level), 2), round(float(wet), 2)])
    return rows


def charts():
    """Columns of the draws: offset variance, variance, lengthscale east, lengthscale north, noise variance."""
    window, exact, wet = (fit(f"spectral/{k}") for k in ("g_win", "g_exact", "f_rain"))
    km = np.arange(0, 4001, 20.0)
    km[0] = 1

    def curve(draws, weights=None):
        weights = np.ones(len(draws)) if weights is None else weights
        return [int(v) for v in rounded(1e6 * density(1000 * draws, km, weights))]

    methods = ("mf", "fr", "nuts")
    q = dict(
        dx=20, ew={k: curve(window[k][:, 2]) for k in methods}, ns={k: curve(window[k][:, 3]) for k in methods},
        ml=[round(float(v) * 1000) for v in window["ml"][2:4]],
        exew=curve(exact["S"][:, 2], exact["W"]), exns=curve(exact["S"][:, 3], exact["W"]),
        ells=np.round(1000 * window["nuts"][::20, 3]).tolist(), rells=np.round(1000 * wet["ell_y"][::20]).tolist(),
        conv=scores_by_size(),
    )  # fmt: skip
    numbers = dict(Q=q)
    save_chart(
        PAGE,
        "p-conv",
        "Error of the score, by number of waves",
        numbers,
        "Orange: sea level. Blue: rain. In nats.",
    )
    save_chart(
        PAGE,
        "p-mean",
        "Lengthscales of the sea level",
        numbers,
        "Blue: mean-field VI. Green: full-rank VI. Purple: NUTS. Orange lines: ML-II.",
    )
    save_chart(
        PAGE,
        "p-ex",
        "NUTS with the waves, and moved to the exact kernel",
        numbers,
        "Purple: with 242 waves. Grey: the same draws, reweighted.",
    )
    save_chart(
        PAGE,
        "p-spec",
        "Share of the variance in waves longer than this",
        numbers,
        "Orange: sea level. Blue: rain. One thin line per draw.",
    )


if __name__ == "__main__":
    pacific()
    storms_and_heat()
    save(
        PAGE,
        "co2",
        "Monthly CO₂ at Mauna Loa",
        co2_figure("Mauna Loa monthly CO₂", "the 15 years to forecast", 1.6),
    )
    charts()
