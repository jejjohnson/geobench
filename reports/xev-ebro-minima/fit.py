"""The coldest night of each winter and the lowest flow of each year, and what their laws say. Writes `fits/fit.json`."""

import json

import numpy as np
from minima import CONFIG as KEPT
from minima import (
    HERE,
    as_array,
    ceiling_of,
    gauge,
    level,
    nights,
    posterior,
    river,
    river_laws,
    smallest,
    three,
    within,
)
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CURVE = np.unique([*np.geomspace(*CONFIG["curve"], CONFIG["kept"]), *CONFIG["periods"]])


def told(cells, w, back=lambda x: x):
    """What one posterior says about some return periods."""
    return dict(
        levels={str(t): three(back(level(t, cells)), w) for t in CONFIG["periods"]},
        curve=[three(back(level(t, cells)), w) for t in CURVE],
        parameters=[three(c, w) for c in cells],
    )


def cuts(series, first):
    """For each month in which the year can start: how many blocks it gives, how often two neighbours have their minimum in the same few weeks, and how many minima come in each month. `first` is the first day of the record, a few days before the first mean over a week."""
    out = []
    for start in range(1, 13):
        found = smallest(series, start)
        # the first and the last block are cut short unless the record starts there
        last = series.time.values[-1]
        begins = found.time.values
        whole = (begins >= first) & (begins + np.timedelta64(364, "D") <= last)
        days = found.time_of_min.values[whole]
        gap = np.diff(days) / np.timedelta64(1, "D")
        months = days.astype("datetime64[M]").astype(int) % 12
        out.append(
            dict(
                blocks=int(whole.sum()),
                pairs=int((gap <= CONFIG["near"]).sum()),
                months=np.bincount(months, minlength=12).tolist(),
            )
        )
    return out


def told_minima(found, shift=0):
    return dict(
        years=(found.time.dt.year.values + shift).tolist(),
        values=found.values.round(2).tolist(),
        days=[str(d)[:10] for d in found.time_of_min.values],
    )


def best(values):
    """The GEV of −x by maximum likelihood: location, scale, shape."""
    return most_likely(-np.asarray(values))


def most_likely(y):
    """The GEV of some numbers by maximum likelihood: location, scale, shape."""
    c, place, width = genextreme.fit(y, 0.2, loc=y.mean(), scale=y.std())
    return [float(place), float(width), float(-c)]  # SciPy's c is −ξ


def unflipped(x):
    """What comes out if nobody flips: the law of maxima put on the minima themselves, beside the right one, both by maximum likelihood."""
    place, width, wrong = most_likely(x)
    forgot = genextreme(-wrong, place, width)
    m, s, xi = best(x)
    right = genextreme(-xi, m, s)
    return dict(
        best=[place, width, wrong],
        levels={str(t): float(forgot.ppf(1 / t)) for t in CONFIG["periods"]},
        flipped={str(t): float(-right.isf(1 / t)) for t in CONFIG["periods"]},
        nats=float(right.logpdf(-x).sum() - forgot.logpdf(x).sum()),
    )


def of_nights():
    lowest, source = nights()
    # a winter has the year of its January
    found = smallest(lowest, KEPT["starts"]["nights"])
    years, x = found.time.dt.year.values + 1, found.values
    cells, w = posterior("nights", x)
    out = told_minima(found, 1) | told(cells, w) | dict(size=lowest.size, best=best(x))
    out["floor"] = three(-ceiling_of(*cells), w)

    # without the months that NOAA lacks
    alone = smallest(lowest[(source == "noaa").to_numpy()], KEPT["starts"]["nights"])
    out["lacking"] = [str(d)[:10] for d in source.index[source == "aemet"]]
    out["alone"] = [
        [int(y), float(a), float(b)]
        for y, a, b in zip(years, alone.values, x, strict=True)
        if a != b
    ]

    # the same nights cut on 1 January: which winters are used twice, and which never
    calendar = smallest(lowest, 1)
    day = calendar.time_of_min
    whole = (calendar.time.dt.year.values >= years[0]) & (
        calendar.time.dt.year.values < years[-1]
    )
    winter = (day.dt.year.values + (day.dt.month.values >= KEPT["starts"]["nights"]))[
        whole
    ]
    out["twice"] = [int(y) for y in winter[1:][np.diff(winter) == 0]]
    out["never"] = sorted(
        {int(y) for y in range(winter[0], winter[-1] + 1)} - {int(y) for y in winter}
    )
    out["calendar"] = told(*posterior("nights", calendar.values[whole]))["levels"]

    # two halves, and the later winters against the law of the first
    halves = [x[years < CONFIG["halves"]], x[years >= CONFIG["halves"]]]
    out["halves"] = []
    for part in halves:
        cells, w = posterior("nights", part)
        out["halves"].append(
            told(cells, w) | dict(many=len(part), mean=float(part.mean()))
        )
        if len(out["halves"]) == 1:
            line = out["halves"][0]["levels"][str(CONFIG["later"])][0]
            out["later"] = dict(
                line=line,
                expected=len(halves[1]) / CONFIG["later"],
                passed=int((halves[1] < line).sum()),
            )
    out["trend"] = float(np.polyfit(years, x, 1)[0] * 10)  # °C in ten years

    out["forgot"] = unflipped(x)
    return out, cuts(lowest, lowest.time.values[0])


def told_laws(x):
    """What each of the three laws says about the river's minima, and how much of it lies below zero."""
    says = {}
    for name, (cells, w, back) in river_laws(x).items():
        says[name] = told(cells, w, back)
        if name != "log":
            floor = -ceiling_of(*cells)
            says[name]["floor"] = three(np.maximum(floor, -1e9), w)
            says[name]["below"] = float(w[floor < 0].sum())
    return says


def zero_mark():
    """The first years of the gauge: how often the lowest 7-day flow is that of a height of zero, and the longest time without a change."""
    first, last = map(str, CONFIG["old"])
    table = gauge()[first:last]
    zero = float(table.flow[table.height == 0].mode()[0])
    week = as_array(table.flow.rolling(KEPT["days"]).mean().dropna())
    lowest = smallest(week, KEPT["starts"]["river"]).to_series()
    same = table.flow.groupby((table.flow.diff() != 0).cumsum())
    longest = same.size().idxmax()
    still = same.get_group(longest)
    return dict(
        zero=zero,
        days=int((table.height == 0).sum()),
        years=len(lowest),
        at_zero=int((lowest - zero).abs().lt(CONFIG["at_zero"]).sum()),
        lowest={day.year: round(float(v), 2) for day, v in lowest.items()},
        still=[str(still.index[0].date()), len(still), float(still.iloc[0])],
    )


def of_river():
    start, flow = KEPT["starts"]["river"], river(1)
    week = smallest(river(), start)
    out = told_minima(week) | dict(
        size=flow.size,
        median=float(np.median(flow)),
        months=[float(np.median(flow[flow.time.dt.month == m])) for m in range(1, 13)],
        old=zero_mark(),
        spans={},
    )
    for name, span in (KEPT["spans"] | {"all": KEPT["river"]}).items():
        found = within(week, span)
        x = found.values
        out["spans"][name] = told_minima(found) | dict(
            laws=told_laws(x), mean=float(x.mean())
        )
    # the years since the dam against the law of those before
    x = within(week, KEPT["spans"]["since"]).values
    law = out["spans"]["before"]["laws"]["floored"]["levels"]
    line = law[str(CONFIG["later"])][0]
    out["later"] = dict(
        line=line,
        expected=len(x) / CONFIG["later"],
        passed=int((x < line).sum()),
    )
    half = len(x) // 2
    out["halves"] = [
        dict(
            mean=float(p.mean()),
            levels=told(*posterior("river", p, floor=True))["levels"],
        )
        for p in (x[:half], x[half:])
    ]
    return out, cuts(river(), flow.time.values[0])


if __name__ == "__main__":
    out = dict(periods=CURVE.tolist(), cuts={})
    for name, make in {"nights": of_nights, "river": of_river}.items():
        out[name], out["cuts"][name] = make()
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
