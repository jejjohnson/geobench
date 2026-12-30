"""Put the filter, a tide table and NOAA's cubic rule to all 19 recorders, on quiet days and on 11 March 2011.

    pixi run dvc repro reports/gp-tide-stream/dvc.yaml:compare

The settings come from one recorder (`fits/settings.csv`). Writes `fits/quiet.csv` (the error of a forecast on 6 to 10
March), `fits/rings.csv` (every alarm, and what caused it), `fits/crests.csv` (the first crest of the tsunami with
each method), `fits/hours.csv` (how far the tide under the wave is from NOAA's) and `fits/figure.npz` (what the
figures show).
"""

import numpy as np
import pandas as pd
from fetch_data import STATIONS
from model import (
    BIG,
    HERE,
    HOUR,
    OLDER,
    PERIODS,
    QUIET,
    SHOCK,
    STATION,
    STEP,
    alarm,
    back,
    listen,
    move,
    readings,
    sea,
    sweep,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


END = CONFIG["end_hours"] * HOUR  # 12 March 16:00: no reading is missing before
TEST = slice(
    *(day * 24 * HOUR for day in CONFIG["test_days"])
)  # the quiet days for the forecasts
LEADS = list(CONFIG["leads"])  # minutes
CUBIC_CM = CONFIG["cubic_cm"]  # NOAA's threshold
EPICENTRES = CONFIG["epicentres"]
FAR = (
    CONFIG["far_hours"] * HOUR
)  # the shaking is over two hours after the earthquake, and no wave is here yet
FASTEST = CONFIG["fastest"]  # m/s, for the wave: an ocean of 6.4 km everywhere
JOIN = CONFIG["join_hours"] * HOUR  # alarms closer than this belong together
WAVE = CONFIG["wave_hours"] * HOUR
WINDOW = CONFIG["window"]  # readings around the alarm, for the figure


def tide_table(y):
    """The six waves of the model with fixed sizes, fitted again each midnight to all readings so far."""
    hours = np.arange(y.shape[1]) * STEP
    X = np.column_stack(
        [
            np.ones(len(hours)),
            *(
                turn(2 * np.pi * hours / period)
                for period in PERIODS
                for turn in (np.cos, np.sin)
            ),
        ]
    )
    table, day = np.full_like(y, np.nan), 24 * HOUR
    for start in range(TEST.start, y.shape[1], day):
        known = slice(0, min(start, QUIET), 4)  # nothing after the earthquake
        size = np.linalg.lstsq(X[known], y[:, known].T, rcond=None)[0]
        table[:, start : start + day] = (X[start : start + day] @ size).T
    return table


def cubic(y, minutes):
    """Mofjeld's rule: a cubic through four averages of 10 minutes, one hour apart. Entry k is a forecast made at k."""
    sums = np.cumsum(np.pad(y, ((0, 0), (1, 0))), 1)
    average = np.full_like(y, np.nan)
    average[:, OLDER - 1 :] = (sums[:, OLDER:] - sums[:, :-OLDER]) / OLDER
    x = (5 + minutes) / 60  # hours from the middle of the last average
    weights = (
        (x + 1) * (x + 2) * (x + 3) / 6,
        -x * (x + 2) * (x + 3) / 2,
        x * (x + 1) * (x + 3) / 2,
        -x * (x + 1) * (x + 2) / 6,
    )
    out = np.full_like(y, np.nan)
    out[:, 3 * HOUR :] = sum(
        w * average[:, (3 - i) * HOUR : y.shape[1] - i * HOUR]
        for i, w in enumerate(weights)
    )
    return out


def ahead(model, means, readings_ahead):
    """The filter's forecast of the height, for each note."""
    A, _ = move(model, readings_ahead * STEP)
    return means @ (A.T @ model["H"])


def groups(rings):
    """The first reading and the length of every group of rings."""
    at = np.flatnonzero(rings)
    if not len(at):
        return []
    return [
        (part[0], len(part))
        for part in np.split(at, np.flatnonzero(np.diff(at) > JOIN) + 1)
    ]


def distance(a, b):
    """Kilometres between two places on the Earth."""
    (p, l), (q, m) = np.radians(a), np.radians(b)
    return 6371 * np.arccos(
        np.sin(p) * np.sin(q) + np.cos(p) * np.cos(q) * np.cos(l - m)
    )


def quiet_errors(stations, y, table, model, means, plan):
    rows = []
    for minutes in LEADS:
        lead = round(minutes * 4)
        truth, made = (
            y[:, TEST.start + lead : TEST.stop],
            slice(TEST.start, TEST.stop - lead),
        )
        A, Q = move(model, lead * STEP)
        bar = np.sqrt(model["H"] @ (A @ plan["P"] @ A.T + Q) @ model["H"] + model["R"])
        guesses = {
            "tide table": table[:, TEST.start + lead : TEST.stop],
            "cubic": cubic(y, minutes)[:, made],
            "filter": ahead(model, means[:, made], lead),
        }
        for name, guess in guesses.items():
            miss = guess - truth
            inside = (
                (np.abs(miss) < 2 * bar).mean(1)
                if name == "filter"
                else np.full(len(y), np.nan)
            )
            rows += [
                (s, minutes, name, e, i, bar if name == "filter" else np.nan)
                for s, e, i in zip(
                    stations, np.sqrt((miss**2).mean(1)), inside, strict=True
                )
            ]
    return pd.DataFrame(
        rows,
        columns=[
            "station",
            "minutes",
            "method",
            "error_cm",
            "inside_two_bars",
            "bar_cm",
        ],
    )


def all_rings(stations, rings, km):
    """Every group of alarms, with its cause.

    The shaking is the first two hours after the earthquake of 11 March, and its tsunami the first alarm after the
    fastest wave could be here. A method that rings already in the hour before either of them has not found it. An
    alarm between the two is for nothing, and so is one on a quiet day, unless it comes when the wave of 9 March can."""
    rows, at, big = [], np.arange(END), BIG * HOUR
    for method, ring in rings.items():
        for i, station in enumerate(stations):
            wave = big + km[i] * 1000 / FASTEST / 3600 * HOUR
            spans = {
                "quiet": (24 * HOUR, big),
                "shaking of 11 March": (big, big + FAR),
                "before the wave": (big + FAR, wave),
                "tsunami of 11 March": (wave, END),
            }
            for cause, (start, stop) in spans.items():
                found = groups(ring[i] & (at >= start) & (at < stop))
                if cause.endswith("11 March"):
                    busy = ring[i, (at >= start - HOUR) & (at < start)].any()
                    found = [] if busy else found[:1]
                rows += [(method, station, km[i], cause, k * STEP, n) for k, n in found]
    table = pd.DataFrame(
        rows, columns=["method", "station", "distance_km", "cause", "hour", "readings"]
    )
    delay = (
        table[
            (table["method"] == "filter") & (table["cause"] == "tsunami of 11 March")
        ].set_index("station")["hour"]
        - BIG
    )
    late = table["hour"] - SHOCK - table["station"].map(delay)
    table.loc[(table["cause"] == "quiet") & late.between(-0.25, 1.0), "cause"] = (
        "tsunami of 9 March"
    )
    return table


def under(model, big, y, detided, means, plan, ring):
    """The tide under the wave, four ways, from 10 minutes before the alarm: (method) -> mean, error bar."""
    start, count = ring - OLDER, WAVE
    P, D = big["P"].copy(), means.shape[1]
    P[:D, :D] = plan["P"]
    use = np.ones(count, bool)
    plans = {
        "stop": (model, sweep(model, ~use, note=plan["P"], keep=True)),
        "own": (big, sweep(big, use, note=P, keep=True)),
    }
    part, out = y[start + 1 : start + 1 + count], {}
    out["listen"] = (
        means[start + 1 : start + 1 + count] @ model["tide"],
        np.full(count, np.sqrt(model["tide"] @ plan["P"] @ model["tide"])),
    )
    for name, (one, sweeps) in plans.items():
        note = np.append(means[start], np.zeros(len(one["H"]) - D))
        m, _ = listen(one, sweeps, part, note)
        out[name] = (
            m[0] @ one["tide"],
            np.array(
                [
                    np.sqrt(one["tide"] @ after @ one["tide"])
                    for _, after in sweeps["notes"]
                ]
            ),
        )
        if name == "own":
            out["back"] = back(one, m[0], sweeps["notes"])
    rest = detided[start + 1 : start + 1 + count] - detided[start - HOUR : start].mean()
    return part, rest, out


if __name__ == "__main__":
    stations, y, detided = readings()
    y, detided = y[:, :END], detided[:, :END]
    settings = pd.read_csv(HERE / "fits/settings.csv").set_index(["model", "setting"])[
        "best"
    ]
    ours, wave, plain = (
        settings[name].to_dict()
        for name in ("with ripples", "the wave", "without ripples")
    )
    model, big = sea(**ours), sea(**ours, **wave)
    runs = {}
    for name, one in (("filter", model), ("filter without ripples", sea(**plain))):
        plan = sweep(one, np.ones(END, bool))
        means, surprise = listen(one, plan, y)
        runs[name] = one, plan, means, surprise / np.sqrt(plan["S"])
    _, plan, means, e = runs["filter"]
    table = tide_table(y)
    curve = np.full_like(y, np.nan)
    curve[:, 1:] = cubic(y, 0.25)[:, :-1]

    quiet_errors(stations, y, table, model, means, plan).to_csv(
        HERE / "fits/quiet.csv", index=False
    )
    km = {
        day: np.array([distance(place, STATIONS[s]) for s in stations])
        for day, place in EPICENTRES.items()
    }
    large, sided, ring = alarm(e)
    rings = {
        "filter": ring,
        "filter without ripples": alarm(runs["filter without ripples"][3])[2],
    }
    rings |= {
        "tide table": np.abs(y - table) > CUBIC_CM,
        "cubic": np.abs(y - curve) > CUBIC_CM,
    }
    causes = all_rings(stations, rings, km["11 March"])
    causes.to_csv(HERE / "fits/rings.csv", index=False)

    first = causes[
        (causes["method"] == "filter") & (causes["cause"] == "tsunami of 11 March")
    ].set_index("station")["hour"]
    first = [round(first[s] * HOUR) for s in stations]
    crests, hours, traces, page = [], [], [], {}
    for i, station in enumerate(stations):
        part, rest, tides = under(
            model, big, y[i], detided[i], means[i], plan, first[i]
        )
        top = int(
            np.argmax(rest[:HOUR])
        )  # the highest water of the first hour, in NOAA's version
        at = first[i] - OLDER + 1 + top
        guesses = {name: part[top] - tide[top] for name, (tide, _) in tides.items()}
        guesses |= {
            "tide table": y[i, at] - table[i, at],
            "cubic": y[i, at] - curve[i, at],
        }
        crests += [
            (station, at * STEP, rest[top], name, value)
            for name, value in guesses.items()
        ]
        for name, (tide, _) in tides.items():
            miss = (part - tide) - rest
            hours += [
                (
                    station,
                    name,
                    end,
                    np.sqrt((miss[(end - 3) * HOUR : end * HOUR] ** 2).mean()),
                )
                for end in (3, 6, 9, 12)
            ]
        traces.append(part[: WINDOW[1]] - tides["own"][0][: WINDOW[1]])
        if station == STATION:
            page = {f"tide_{name}": np.stack(both) for name, both in tides.items()} | {
                "page_start": first[i] - OLDER + 1,
                "page_noaa": rest,
            }
    pd.DataFrame(
        crests, columns=["station", "hour", "noaa_cm", "method", "crest_cm"]
    ).to_csv(HERE / "fits/crests.csv", index=False)
    pd.DataFrame(hours, columns=["station", "method", "hours_after", "miss_cm"]).to_csv(
        HERE / "fits/hours.csv", index=False
    )

    small = causes[
        (causes["method"] == "filter") & (causes["cause"] == "tsunami of 9 March")
    ].set_index("station")["hour"]
    cuts = {}
    for day, starts in (
        ("11 March", dict(zip(stations, first, strict=True))),
        ("9 March", {s: round(h * HOUR) for s, h in small.items()}),
    ):
        for station, k in starts.items():
            i = stations.index(station)
            before = (
                y[i, k + WINDOW[0] : k - OLDER + 1]
                - means[i, k + WINDOW[0] : k - OLDER + 1] @ model["tide"]
            )
            _, _, tides = under(model, big, y[i], detided[i], means[i], plan, k)
            after = (y[i, k - OLDER + 1 : k - OLDER + 1 + WAVE] - tides["back"][0])[
                : WINDOW[1] + OLDER
            ]
            cuts[f"{day} {station}"] = np.append(before, after)
    i = stations.index(STATION)
    np.savez_compressed(
        HERE / "fits/figure.npz",
        surprise=e[i],
        large=large[i],
        sided=sided[i],
        ring=ring[i],
        height=y[i],
        **page,
        **cuts,
    )
    print(
        causes.groupby(["method", "cause"]).agg(
            rings=("hour", "size"), stations=("station", "nunique")
        )
    )
