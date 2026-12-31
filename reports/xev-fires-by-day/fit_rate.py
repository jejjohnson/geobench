"""Tutorial 22.1: a map, a clock, a clock for each place, and the weather of the day, scored on hidden years. Writes `fits/rate.json` and `fits/rate.npy`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:fit_rate
"""

import json

import numpy as np
import pandas as pd
from by_day import CONFIG as SHARED, HERE, Days, Gain, fit, grouped, log_rate
from fires import squares

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WEATHER = ("thirst", "wind", "rain")


def inside(days, density):
    """For each fire, the log of the map at its square against the mean of its box."""
    even = days.share(density) / days.area
    return np.log(density / even[days.box])[days.fires.cell]


def shape(table):
    """How far a table of squares and months is from a map times a clock: chi-square."""
    apart = table.sum(1, keepdims=True) * table.sum(0) / table.sum()
    keep = apart > 0
    return float(((table - apart)[keep] ** 2 / apart[keep]).sum())


def apart(days, rng):
    """Is the table of squares and months a map times a clock? Against fires that change their days, and days that change their dates."""
    square = squares(days.land.middle, CONFIG["square"])[days.fires.cell]
    month, day = days.dates.month.to_numpy() - 1, days.fires.day.to_numpy()
    many = square.max() + 1

    def found(months):
        table = np.zeros((many, 12))
        np.add.at(table, (square, months), 1)
        return shape(table)

    return dict(
        found=found(month[day]),
        fires=[found(rng.permutation(month[day])) for _ in range(CONFIG["shuffles"])],
        days=[found(rng.permutation(month)[day]) for _ in range(CONFIG["shuffles"])],
    )


def curves(days, beta):
    """The factor of each kind of weather on the rate, against its middle in summer, with the two others at theirs."""
    summer = days.known & days.dates.month.isin(range(CONFIG["summer"][0], CONFIG["summer"][1] + 1))
    raw = {k: days.weather[k] for k in WEATHER}
    middle = {k: float(np.median(v[:, summer])) for k, v in raw.items()}

    def effect(name, at):
        scaled = []
        for k in WEATHER:
            bend = np.asarray if k == "wind" else lambda v: np.log(v + SHARED["tail"])
            some = bend(raw[k][:, days.known])
            scaled.append((bend(np.asarray(at) if k == name else np.float64(middle[k])) - some.mean()) / some.std())
        dry, wind, rain = np.broadcast_arrays(*scaled)
        return beta @ np.stack([dry, wind, rain, dry**2, wind**2, dry * wind])

    out = {}
    for name in WEATHER:
        low, high, many = CONFIG["curve"][name]
        at = np.linspace(low, high, int(many))
        ends = CONFIG["from_to"][name]
        line = effect(name, ends)
        out[name] = dict(at=rounded(at, 2), factor=rounded(np.exp(effect(name, at) - effect(name, [middle[name]])), 3), middle=middle[name], ends=ends, times=float(np.exp(line[1] - line[0])))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    days, one = Days(), 1.0
    gain, hidden = Gain(days), ~days.known

    # the map: the width of its bumps is chosen inside the known years
    early = np.asarray(days.dates.year <= CONFIG["choose"])
    later = days.known & ~early
    there = later[days.fires.day]
    widths = {
        f"{km:g}": float(inside(days, density)[there].mean() + np.log(days.share(density) / days.area)[days.fires.box][there].mean() + np.log(days.area.sum()))
        for km in SHARED["widths"]
        for density in [days.map(early, km)]
    }
    best = max(widths, key=widths.get)
    if float(best) != SHARED["width"]:
        raise ValueError(f"the best width is {best} km, and the other pages use `by_day.width`")
    density = days.map(days.known, float(best))
    offset, fine = np.log(days.share(density))[:, None], inside(days, density)

    season, place, today = days.season(SHARED["waves"]), days.season_by_place(), days.today()
    steps = {
        "map": [one],
        "season": [one, *season],
        "place": [one, *season, *place],
        "apart": [one, *season, *today],
        "heat": [one, *season, *place, *days.today("heat")],
        "weather": [one, *season, *place, *today],
    }
    logs, sums, slopes = {}, {}, {}
    for name, columns in steps.items():
        slopes[name] = fit(days, columns, offset)[0]
        logs[name] = log_rate(days, columns, offset, slopes[name])
        sums[name] = gain(logs[name], fine)
    # the best clock that one could have: it knows how many fires each day will have
    came = days.counts.sum(0)
    clock = np.log(np.maximum(came, 1e-9))
    sums["perfect"] = gain(offset - np.log(np.exp(offset).sum()) + clock, fine)
    scores = {k: gain.said(v) for k, v in sums.items()}
    order = [k for k in steps if k not in ("apart", "heat")]
    lead = {
        name: gain.said(sums[b] - sums[a])
        for a, b in [*zip(order, order[1:], strict=False), ("heat", "weather"), ("apart", "weather"), ("map", "place")]
        for name in [b if (a, b) in zip(order, order[1:], strict=False) else f"{b} over {a}"]
    }

    # each region's year: the share of its fires in each month
    centre = pd.read_csv(HERE / "data/boxes.csv").groupby(days.box).latitude.first().to_numpy()
    month = days.dates.month.to_numpy()
    regions = {}
    for name, (south, north) in CONFIG["regions"].items():
        some = (centre >= south) & (centre < north)
        regions[name] = dict(
            fires=int(days.counts[some].sum()),
            came=[float(days.counts[some][:, month == m].sum()) for m in range(1, 13)],
            fitted={
                k: [
                    float(np.exp(logs[k])[some][:, days.known & (month == m)].sum())
                    for m in range(1, 13)
                ]
                for k in ("season", "place")
            },
            known=[
                float(days.counts[some][:, days.known & (month == m)].sum()) for m in range(1, 13)
            ],
        )

    # are the numbers right? Hidden box days in groups, and each year's sum
    rate = np.exp(logs["weather"])
    expected, seen = rate[:, hidden].ravel(), days.counts[:, hidden].ravel()
    group = grouped(expected, CONFIG["groups"])
    years = days.dates.year.to_numpy()
    # one part of the year at a time: is the level off in each of them?
    months = {k: np.isin(month, v) for k, v in CONFIG["months"].items()}
    level = {
        k: {n: [int(came[some & use].sum()), float(rate[:, some & use].sum())] for n, use in dict(known=days.known, hidden=hidden).items()}
        for k, some in months.items()
    }
    # the winter before the day of the story, in the north
    story, north = CONFIG["story"], centre >= CONFIG["story"]["north"]
    day = days.dates.get_loc(story["day"])
    rain, thirst = (days.weather[k][north].mean(0) for k in ("rain", "thirst"))
    winter = {
        int(y): float(rain[(days.dates >= f"{y - 1}-12-01") & (days.dates < f"{y}-03-01")].sum())
        for y in np.unique(years)[1:]
    }
    like = month == days.dates[day].month
    of_the_day = dict(
        came=int(came[day]),
        north=int(days.counts[north, day].sum()),
        winter=winter,
        middle=float(np.median(list(winter.values()))),
        thirst=float(thirst[day]),
        usual=float(np.median(thirst[like])),
        above=float((thirst[like] < thirst[day]).mean()),
        season=float(np.exp(logs["place"][:, day]).sum()),
        weather=float(rate[:, day].sum()),
    )
    shown = [(pd.Timestamp(d) - days.dates[0]).days for d in CONFIG["shown"]]
    out = dict(
        fires=int(days.counts.sum()),
        hidden=int(seen.sum()),
        boxes=len(days.area),
        width=best,
        widths=widths,
        scores=scores,
        lead=lead,
        regions=regions,
        curves=curves(days, slopes["weather"][-len(today) :]),
        apart=apart(days, rng),
        groups=dict(
            expected=[float(expected[group == g].mean()) for g in range(CONFIG["groups"])],
            seen=[float(seen[group == g].mean()) for g in range(CONFIG["groups"])],
        ),
        years={
            int(y): dict(
                came=int(days.counts[:, years == y].sum()),
                expected=float(rate[:, years == y].sum()),
            )
            for y in np.unique(years)
        },
        level=level,
        story=of_the_day,
        daily=dict(
            came=came[hidden].astype(int).tolist(),
            season=rounded(np.exp(logs["place"])[:, hidden].sum(0), 1),
            weather=rounded(rate[:, hidden].sum(0), 1),
        ),
        busiest=[
            [str(days.dates[i].date()), int(came[i]), float(rate[:, i].sum())]
            for i in np.argsort(-came * hidden)[: len(shown)]
        ],
        half_of_fires=int((np.cumsum(np.sort(came)[::-1]) < came.sum() / 2).sum()) + 1,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/rate.json").write_text(json.dumps(out, indent=1))
    np.save(HERE / "fits/rate.npy", np.stack([logs["place"][:, shown], logs["weather"][:, shown]]))
    for k in ("widths", "curves", "scores", "lead", "half_of_fires", "years", "level", "story"):
        print(k, out[k])
    a = out["apart"]
    print("apart", a["found"], np.quantile(a["fires"], [0.05, 0.95]), np.quantile(a["days"], [0.05, 0.95]), max(a["days"]))
    print({k: (np.array(v["came"]) / sum(v["came"])).round(3) for k, v in regions.items()})
