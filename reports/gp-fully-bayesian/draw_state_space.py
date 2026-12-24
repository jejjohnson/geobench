"""The figures of the State space page, from the saved fits: the Florida Current, two stations and CO₂.

    pixi run dvc repro reports/gp-fully-bayesian/dvc.yaml:state-space

The smoothed curves are worked out here, by a Kalman smoother at settings that a fit saved. Nothing is
fitted here.
"""

import numpy as np
import pandas as pd
from figures import (
    REPORTS,
    band,
    co2_figure,
    co2_record,
    density,
    fit,
    line,
    panel,
    points,
    rounded,
    save,
    save_chart,
)
from scipy.linalg import block_diag, expm
from scipy.special import ive


PAGE = "state-space"
TOYS = REPORTS / "gp-state-space-toys"
YEAR = 365.25
BAND = "90 % band"


def series(name):
    """Days since 1970, the readings (NaN where nothing was measured), and the table."""
    table = pd.read_csv(TOYS / f"series/{name}.csv")
    days = (pd.to_datetime(table["date"]) - pd.Timestamp(0)).dt.days.to_numpy(float)
    return days, table["y"].to_numpy(float), table


def day(text):
    return (pd.Timestamp(text) - pd.Timestamp(0)).days


def one_kernel(name):
    """GeoBench's own fit, and its settings in natural units."""
    with np.load(TOYS / f"fits/{name}.all.0.npz") as stored:
        saved = {k: stored[k] for k in stored.files}
    pairs = zip(saved["setting_names"], saved["search_vector"])
    return saved, {
        k: float(v if k in ("level", "shape") else np.exp(v)) for k, v in pairs
    }


# --- kernels as linear SDEs: the drift F and the stationary covariance P of the state


def matern(variance, length, order):
    """Matérn-1/2, 3/2 or 5/2 (order 0, 1, 2): the state is f and its first `order` derivatives."""
    rate = np.sqrt(2 * order + 1) / length
    if order == 0:
        return np.array([[-rate]]), np.array([[variance]])
    if order == 1:
        return np.array([[0, 1], [-(rate**2), -2 * rate]]), np.diag(
            [variance, rate**2 * variance]
        )
    slope = rate**2 * variance / 3
    drift = np.array([[0, 1, 0], [0, 0, 1], [-(rate**3), -3 * rate**2, -3 * rate]])
    return drift, np.array(
        [[variance, 0, -slope], [0, slope, 0], [-slope, 0, rate**4 * variance]]
    )


def periodic(variance, length, period, harmonics):
    """A constant and `harmonics` pairs of cosine and sine."""
    drifts, covariances = [], []
    for j in range(harmonics + 1):
        turn = 2 * np.pi * j / period
        drifts.append(np.array([[0, -turn], [turn, 0]]))
        covariances.append((2 if j else 1) * variance * ive(j, length**-2) * np.eye(2))
    return block_diag(*drifts), block_diag(*covariances)


def product(one, two):
    (f1, p1), (f2, p2) = one, two
    return np.kron(f1, np.eye(len(f2))) + np.kron(np.eye(len(f1)), f2), np.kron(p1, p2)


def add(*kernels):
    return block_diag(*(f for f, _ in kernels)), block_diag(*(p for _, p in kernels))


def smooth(kernels, seen_as, times, values, levels, noise):
    """Kalman filter and Rauch-Tung-Striebel smoother, for several draws of the settings at once.

    Args:
        kernels: One (F, P) per draw, all of one size.
        seen_as: The row H that reads f off the state, (d,).
        times: Sorted, (T,).
        values: The readings, NaN where nothing was measured, (T,).
        levels: The mean of f, one per draw, (S,).
        noise: The noise variance, one per draw, (S,).

    Returns:
        The smoothed state (S, T, d), and the variance of f (S, T).
    """
    drift, stationary = (np.stack(k) for k in zip(*kernels))
    draws, size = drift.shape[:2]
    steps = {}  # one transition per distinct gap
    mean, cov = np.zeros((draws, size)), stationary
    filtered, ahead, moves = [], [], []
    for value, gap in zip(values, np.diff(times, prepend=times[0]).round(9)):
        if gap not in steps:
            move = np.stack([expm(f * gap) for f in drift])
            steps[gap] = move, stationary - move @ stationary @ move.mT
        move, extra = steps[gap]
        mean, cov = np.matvec(move, mean), move @ cov @ move.mT + extra
        ahead.append((mean, cov)), moves.append(move)
        if np.isfinite(value):
            reach = cov @ seen_as
            gain = reach / (reach @ seen_as + noise)[:, None]
            mean = mean + gain * (value - levels - mean @ seen_as)[:, None]
            cov = cov - gain[:, :, None] * reach[:, None]
        filtered.append((mean, cov))
    states, variance = (
        np.empty((draws, len(times), size)),
        np.empty((draws, len(times))),
    )
    for k in reversed(range(len(times))):
        if k < len(times) - 1:
            (m0, p0), (m1, p1) = filtered[k], ahead[k + 1]
            back = np.linalg.solve(p1, moves[k + 1] @ p0).mT
            mean, cov = (
                m0 + np.matvec(back, mean - m1),
                p0 + back @ (cov - p1) @ back.mT,
            )
        states[:, k], variance[:, k] = mean, cov @ seen_as @ seen_as
    return states, variance


# --- the Florida Current


def transport_curves(draws):
    """The smoothed transport in Sv for each draw, its variance, and its quick, slow and yearly pieces."""
    days, values, _ = series("transport")
    kernels = [
        add(matern(fast**2, fast_length, 1), matern(slow**2, slow_length, 0), periodic(wave**2, wave_length, YEAR, 2))
        for fast, fast_length, slow, slow_length, wave, wave_length in zip(
            *(draws[k] for k in ("fast_sd", "fast_ell", "slow_sd", "slow_ell", "wave_sd", "wave_ell"))
        )
    ]  # fmt: skip
    seen_as = np.array([1.0, 0, 1, 1, 0, 1, 0, 1, 0])
    states, variance = smooth(
        kernels, seen_as, days, values, draws["level"], draws["noise"] ** 2
    )
    yearly = states[:, :, 3::2].sum(2) + draws["level"][:, None]
    return dict(
        all=states @ seen_as + draws["level"][:, None],
        variance=variance,
        quick=states[:, :, 0],
        slow=states[:, :, 2],
        wave=yearly,
    )


def running_year(values):
    """A running mean over a year, where at least half of it was measured."""
    return (
        pd.Series(values).rolling(365, center=True, min_periods=183).mean().to_numpy()
    )


def dated(*panels, **more):
    return dict(kind="series", columns=1, dates=True, panels=list(panels)) | more


def transport():
    days, values, _ = series("transport")
    three_years = [day("2010-01-01"), day("2013-01-01")]
    gap = [[day("1998-10-23"), day("2000-06-20"), "hidden"]]
    save(PAGE, "tr-data", "Transport of the Florida Current", dated(
        panel("Forty years, one reading a day", line(days, values, "daily reading", "f4", 0.7),
              line(days, running_year(values), "average over a year", "ink", 1.6), unit="transport, Sv", window=1, shade=gap),
        panel("Up close", points(days, values, "daily reading", "f4"), unit="transport, Sv", start=three_years),
    ))  # fmt: skip

    _, settings = one_kernel("transport")
    draws = fit("state-space/g_fullfr_fr")
    best = transport_curves({k: np.array([v]) for k, v in settings.items()})
    curves = transport_curves({k: v[:50] for k, v in draws.items()})
    mean = curves["all"].mean(0)
    reach = 1.645 * np.sqrt(curves["variance"].mean(0) + curves["all"].var(0))
    save(PAGE, "tr-hole", "The transport through its longest gap", dated(
        panel("The transport, with its longest gap", band(days, mean - reach, mean + reach, BAND, "f3"),
              points(days, values, "daily transport", "f4"), line(days, best["wave"][0], "the yearly wave alone", "f1", 1.5, (5, 4)),
              line(days, mean, "average of 50 smoothed curves", "f3"),
              unit="transport, Sv", start=[day("1998-07-01"), day("2000-10-01")], digits=1),
        height=290,
    ))  # fmt: skip

    day_of_year = pd.to_datetime(days[:366], unit="D").dayofyear.to_numpy() - 1
    order = np.argsort(day_of_year)[::3]
    waves, x = curves["wave"][:, :366][:, order], day_of_year[order].astype(float)
    low, high = np.percentile(waves, [5, 95], axis=0).round(2)
    save(PAGE, "tr-wave", "The yearly wave of the transport", dict(
        kind="series", columns=1, say="day % of the year", decimals=0, height=200,
        panels=[panel("The yearly wave", band(x, low, high, BAND, "f3"), line(x, waves.mean(0).round(2), "average of 50 draws", "f3", 2), unit="Sv", digits=1)],
    ))  # fmt: skip
    save(
        PAGE,
        "tr-parts",
        "The slow and the quick piece of the transport, at the best settings",
        dated(
            panel(
                "The slow piece",
                line(days, best["slow"][0], "slow piece", "f2", 1.5),
                unit="Sv",
                shade=gap,
                digits=1,
            ),
            panel(
                "The quick piece",
                line(days, best["quick"][0], "quick piece", "f4", 1.2),
                unit="Sv",
                start=three_years,
                digits=1,
            ),
            height=200,
        ),
    )


# --- two stations


def stations():
    days, wet, table = series("wet_day")
    shown = table["date"].between("2009-01-01", "2010-12-31").to_numpy()
    days, wet = days[shown], wet[shown]
    gauge = points(days, wet, "what the gauge said: 1 rain, 0 dry", "f4", ticks=True)

    when, apart, table = series("station_gap")
    part = table["date"].between("2015-07-01", "2016-12-31").to_numpy()
    when, apart, wrong = (
        when[part],
        np.array(rounded(apart[part], 1)),
        table["wrong_date"].to_numpy()[part] == 1,
    )

    def readings(late):
        right, moved = np.where(wrong, np.nan, apart), np.where(wrong, apart, np.nan)
        return points(when, right, "station minus neighbours", "f4"), points(
            when, moved, late, "f1", "hidden"
        )

    save(
        PAGE,
        "two-data",
        "Rain in Madrid, and a station in the Pyrenees with wrong dates",
        dated(
            panel(
                "Madrid, 1 mm of rain or more",
                gauge,
                unit="",
                limits=[-0.4, 1.4],
                ticks=[[0, "dry"], [1, "rain"]],
                digits=0,
            ),
            panel(
                "The Pyrenees station minus its neighbours",
                *readings("filed under the wrong date, left in"),
                unit="°C",
                digits=1,
            ),
            height=210,
        ),
    )

    gaussian, student = (
        one_kernel("gap_gaussian_fixed")[0],
        one_kernel("gap_student_ep")[0],
    )
    centre, reach = (
        student["latent_mean"][part].round(2),
        1.96 * np.sqrt(student["latent_variance"][part]).round(2),
    )
    save(PAGE, "gap-fit", "Two kinds of noise on readings with wrong dates", dated(
        panel("Two kinds of noise on the same readings", band(when, centre - reach, centre + reach, "Student-t, 95 % band", "f3"),
              *readings("wrong date"), line(when, gaussian["latent_mean"][part].round(2), "Gaussian noise", "f2", 1.6),
              line(when, centre, "Student-t noise", "f3"), unit="°C", digits=1),
        height=290,
    ))  # fmt: skip

    joint = fit("state-space/rain_joint_nuts")
    save(PAGE, "rain-fit", "The chance of rain in Madrid, by joint NUTS", dated(
        panel("The chance of rain on each day", band(days, joint["lo"].round(3), joint["hi"].round(3), BAND, "f3"), gauge,
              line(days, joint["p"].round(3), "chance of rain", "f3", 1.6), unit="", limits=[-0.08, 1.08], ticks=[[0, "0"], [0.5, "0.5"], [1, "1"]], digits=2),
        height=270,
    ))  # fmt: skip


# --- CO₂


def co2():
    year, ppm, n = co2_record()
    past, later, level, scale = year[:n], year[n:], ppm[:n].mean(), ppm[:n].std()
    record = co2_figure(
        "Monthly CO₂ at Mauna Loa", "the 15 years to forecast (shaded)", 5
    )
    record["panels"][0]["layers"][1]["y"] = np.full(
        len(later), np.nan
    )  # the axis stays open, the answer stays hidden
    save(PAGE, "rec", "Monthly CO₂ at Mauna Loa", record)

    best, draws = fit("state-space/co2_ml2"), fit("state-space/co2_fr")
    ends = {
        k: (
            (f["mean"] - 1.96 * f["sd"]).round(1),
            (f["mean"] + 1.96 * f["sd"]).round(1),
        )
        for k, f in (("best", best), ("draws", draws))
    }
    save(PAGE, "co2-sol", "CO₂ fifteen years ahead", dict(
        kind="series", columns=1, say="%", decimals=2, height=320,
        panels=[panel(
            "Fifteen years ahead", band(later, *ends["draws"], "full-rank VI, 95 % band", "f3"),
            line(later, ends["best"][0], "ML-II, lower end of its 95 % band", "f2", 1, (4, 3)),
            line(later, ends["best"][1], "ML-II, upper end", "f2", 1, (4, 3)), line(later, best["mean"].round(1), "ML-II, one forecast", "f2", 1.6),
            line(later, draws["mean"].round(1), "full-rank VI, average of 50 forecasts", "f3", 1.6), line(past, ppm[:n], "training months", "f4", 1.6),
            line(later, ppm[n:], "measured, kept back", "f1", 1.6), unit="CO₂, ppm", start=[1998.4, 2019.4], digits=1,
        )],
    ))  # fmt: skip

    s = {k[3:]: float(v[0]) for k, v in best.items() if k.startswith("th_")}
    season = product(
        matern(s["seas_var"], s["seas_ell"], 0),
        periodic(1.0, s["per_ell"], s["period"], 6),
    )
    parts = [
        matern(s["trend_var"], s["trend_ell"], 2),
        season,
        matern(s["med_var"], s["med_ell"], 1),
        matern(s["short_var"], s["short_ell"], 0),
    ]
    seen_as = np.array([1.0, 0, 0] + [1, 0] * 7 + [1, 0, 1])
    state, _ = smooth(
        [add(*parts)],
        seen_as,
        past,
        (ppm[:n] - level) / scale,
        np.zeros(1),
        np.array([s["noise_var"]]),
    )
    state = scale * state[0]
    pieces = [
        ("Trend, ppm", state[:, 0] + level, "trend", "f4", 1.8, 1),
        ("Slope of the trend, ppm per year", state[:, 1], "slope", "f2", 1.8, 2),
        ("Yearly cycle, ppm", state[:, 3:17:2].sum(1), "yearly cycle", "f3", 1.3, 1),
        ("Swings over a few years, ppm", state[:, 17], "swings", "f1", 1.8, 1),
    ]
    save(PAGE, "co2-parts", "The pieces of the CO₂ record, at the best settings", dict(
        kind="series", columns=2, height=190, say="%", decimals=2,
        panels=[panel(title, line(past, y.round(2), name, colour, width), unit="", digits=digits) for title, y, name, colour, width, digits in pieces],
    ))  # fmt: skip


def charts():
    best, ml2, joint, laplace = (
        fit(f"state-space/{k}")
        for k in (
            "co2_ml2",
            "g_winml_ml",
            "rain_joint_nuts",
            "rain_laplace_fullrank_vi",
        )
    )
    co2_draws = {k: fit(f"state-space/co2_{k}") for k in ("mf", "fr")}
    names = dict(
        mf="g_winmf_mf",
        fr="g_winfr_fr",
        nuts="g_winnuts_nuts",
        Fmf="g_fullmf_mf",
        Ffr="g_fullfr_fr",
    )
    window = {k: fit(f"state-space/{v}") for k, v in names.items()}
    current, wet = one_kernel("transport")[1], one_kernel("wet_day")[1]

    # the grids are those of charts/state-space.js
    years, periods = np.arange(20, 400.1, 5.0), np.arange(0.98, 1.0201, 0.0005)
    lengths, sizes = np.linspace(2.6, 4.8, 111), np.linspace(0.02, 2.6, 130)
    spells, swings = np.linspace(0.6, 14, 135), np.linspace(0.3, 9, 117)
    rains = dict(joint=joint, lap=laplace)
    numbers = dict(D=dict(
        post=dict(
            ell={k: rounded(1e5 * density(f["th_trend_ell"], years)) for k, f in co2_draws.items()},
            per={k: rounded(density(f["th_period"], periods, logs=False), 2) for k, f in co2_draws.items()},
            ml2=[float(best["th_trend_ell"][0]), float(best["th_period"][0])],
        ),
        tpost=dict(
            ell={k: rounded(density(f["fast_ell"], lengths), 4) for k, f in window.items()},
            slow={k: rounded(density(f["slow_sd"], sizes), 4) for k, f in window.items()},
            ml=[float(ml2["fast_ell"][0]), float(ml2["slow_sd"][0])], best=[current["fast_ell"], current["slow_sd"]],
        ),
        rpost=dict(
            ell={k: rounded(density(f["fast_ell"], spells), 4) for k, f in rains.items()},
            sd={k: rounded(density(f["fast_sd"], swings), 4) for k, f in rains.items()},
            best=[wet["fast_ell"], wet["fast_sd"]],
        ),
    ))  # fmt: skip
    methods = "Blue: mean-field VI. Green: full-rank VI. Purple: NUTS. Orange line: ML-II. Dashed: the best settings of the whole record."
    save_chart(
        PAGE,
        "p-fast",
        "Lengthscale of the quick piece",
        numbers,
        f"{methods} The narrow curves use the whole record.",
    )
    save_chart(
        PAGE,
        "p-slow",
        "Size of the slow piece",
        numbers,
        f"{methods} The narrow curves use the whole record.",
    )
    save_chart(
        PAGE,
        "p-ell",
        "Lengthscale of the CO₂ trend",
        numbers,
        "Blue: mean-field VI. Green: full-rank VI. Orange line: ML-II.",
    )
    save_chart(
        PAGE,
        "p-per",
        "Period of the CO₂ cycle",
        numbers,
        "Blue: mean-field VI. Green: full-rank VI. Orange line: ML-II. Dashed: one year.",
    )
    save_chart(
        PAGE,
        "p-rell",
        "How long a wet spell lasts",
        numbers,
        "Green: joint NUTS. Purple: Laplace evidence. Dashed: the best settings of the whole record.",
    )
    save_chart(
        PAGE,
        "p-rsd",
        "Size of the swings in the chance of rain",
        numbers,
        "Green: joint NUTS. Purple: Laplace evidence. Dashed: the best settings of the whole record.",
    )


if __name__ == "__main__":
    transport()
    stations()
    co2()
    charts()
