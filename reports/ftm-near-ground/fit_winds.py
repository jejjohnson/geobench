"""The numbers of tutorial 2.3: how far the wind of a weather model is from the wind."""

import numpy as np
from geophysix.earth import great_circle_distance
from geophysix.wind import wind_components, wind_direction
from scipy.optimize import minimize
from scipy.stats import norm, rice
from weather import (
    CONFIG as WEATHER,
    PLACES,
    airport,
    days,
    hours,
    mast,
    model,
    ranged,
    save,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KNOT = CONFIG["knot"]


def turned_north(east, north, place):
    """HRRR's parts follow the lines of its own map, which lean away from the north the
    further a place lies from the middle of the map."""
    grid = CONFIG["grid"]
    lean = np.radians(
        np.sin(np.radians(grid["touches"])) * (PLACES[place]["at"][1] - grid["middle"])
    )
    return (
        np.cos(lean) * east + np.sin(lean) * north,
        np.cos(lean) * north - np.sin(lean) * east,
    )


def winds_of(place):
    """Both models at a place, as parts to the east and to the north, one row an hour."""
    era, fine = model("era5", place), model("hrrr", place)
    ahead = {n: np.full(len(era["u10"]), np.nan) for n in ("u10", "v10")}
    for k, hour in enumerate(CONFIG["hours"]):
        for n in ahead:
            ahead[n][hour::24] = fine[f"{n}_ahead"][:, k]
    now = turned_north(fine["u10"], fine["v10"], place)
    return dict(
        era=(era["u10"], era["v10"]),
        fine=now,
        ahead=turned_north(ahead["u10"], ahead["v10"], place),
        both=((era["u10"] + now[0]) / 2, (era["v10"] + now[1]) / 2),
    )


def noon(places, kind):
    """The hours around noon at some places, one below the other."""
    when = hours()
    here = np.isin(when.astype("datetime64[h]").astype(int) % 24, CONFIG["hours"])
    rows = []
    for number, place in enumerate(places):
        if kind == "airport":
            seen = airport(place)
        else:
            seen = dict(wind=mast(place, when.astype("datetime64[m]"))["wind"])
            seen["turn"] = np.full(len(when), np.nan)
        parts = winds_of(place)
        row = dict(wind=seen["wind"], turn=seen["turn"])
        row |= {k: np.hypot(*v) for k, v in parts.items()}
        row |= {f"{k}_turn": np.asarray(wind_direction(*v)) for k, v in parts.items()}
        row |= dict(
            place=np.full(len(when), number),
            day=days("permian"),
            hour=np.arange(len(when)),
        )
        rows.append({k: v[here] for k, v in row.items()})
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    good = np.all([np.isfinite(d[k]) for k in ("wind", "era", "fine", "ahead")], axis=0)
    return {k: v[good] for k, v in d.items()}


def against(d, name):
    """A model against what was measured, every place together."""
    off, mean = d[name] - d["wind"], d["wind"].mean()
    turned = (d[f"{name}_turn"] - d["turn"] + 180) % 360 - 180
    turned = np.abs(turned[np.isfinite(d["turn"]) & (d["wind"] >= CONFIG["turning"])])
    rows = []
    for a, b in zip(CONFIG["edges"], CONFIG["edges"][1:], strict=False):
        here = (d[name] >= a) & (d[name] < b)
        if here.sum() < CONFIG["fewest"]:
            continue
        q = np.quantile(d["wind"][here], CONFIG["parts"])
        rows.append(
            dict(model=float(d[name][here].mean()), count=int(here.sum()), seen=q)
        )
    return dict(
        mean=float(mean),
        bias=float(off.mean()),
        rms=float(np.sqrt(np.mean(off**2))),
        scatter=float(off.std() / mean),
        fit=float(np.corrcoef(d[name], d["wind"])[0, 1]),
        turned=float(np.quantile(turned, CONFIG["usual"])) if len(turned) else None,
        bins=rows,
    )


def alike(d, name):
    """How well a model follows the wind of each place, and the average over the places. A
    correlation doesn't care that a mast is lower than the wind of a model."""
    rows = [
        float(np.corrcoef(d[name][d["place"] == p], d["wind"][d["place"] == p])[0, 1])
        for p in np.unique(d["place"])
    ]
    return rows, float(np.mean(rows))


def leads(d):
    """How much better than ERA5 the fine model follows the wind, with its range over
    redraws of the days."""

    def value(w, name):
        out = []
        for p in np.unique(d["place"]):
            here = d["place"] == p
            score = lambda m, h=here: np.cov(
                d[m][h], d["wind"][h], fweights=w[h].astype(int)
            )
            a, b = score(name), score("era")
            out.append(
                a[0, 1] / np.sqrt(a[0, 0] * a[1, 1])
                - b[0, 1] / np.sqrt(b[0, 0] * b[1, 1])
            )
        return np.mean(out)

    return {n: ranged(lambda w, n=n: value(w, n), d["day"]) for n in ("fine", "ahead")}


def gaps():
    """What a wind from some minutes earlier says of the wind now, at the masts."""
    when = hours().astype("datetime64[m]")
    here = np.isin(hours().astype(int) % 24, CONFIG["hours"])
    rows = []
    for place in CONFIG["masts"]:
        now = mast(place, when[here])["wind"]
        row = []
        for gap in CONFIG["gaps"]:
            then = mast(place, when[here] - np.timedelta64(gap, "m"))["wind"]
            good = np.isfinite(now) & np.isfinite(then)
            row.append(float(np.std(now[good] - then[good]) / now[good].mean()))
        rows.append(row)
    # the airports have a wind an hour, and there the models are judged
    back, far = [g // 60 for g in CONFIG["gaps"] if g % 60 == 0], []
    for place in CONFIG["airports"]:
        wind = airport(place)["wind"]
        at = np.flatnonzero(here)
        at = at[at >= max(back)]
        off = [wind[at] - wind[at - b] for b in back]
        far.append([float(np.nanstd(o) / np.nanmean(wind[at])) for o in off])
    return dict(
        minutes=CONFIG["gaps"],
        places=rows,
        mean=np.mean(rows, 0),
        airports=dict(minutes=[60 * b for b in back], mean=np.mean(far, 0)),
    )


# ---- an error bar: the true wind is the model's arrow, stretched, plus an unknown arrow
def chance_below(speed, wind, rule):
    """The chance that the true speed is below `speed`, when the model says `wind`."""
    stretch, still, grows = rule
    spread = np.sqrt(still**2 + (grows * wind) ** 2)
    return rice.cdf(speed / spread, stretch * wind / spread)


def knots(wind):
    """The lowest and the highest wind that an airport writes down as `wind`."""
    low, high = wind - KNOT / 2, wind + KNOT / 2
    none = wind < CONFIG["calm"] * KNOT
    return np.where(none, 0.0, low), np.where(none, CONFIG["calm"] * KNOT, high)


def learn(wind, model_wind):
    low, high = knots(wind)

    def cost(x):
        rule = (np.exp(x[0]), np.exp(x[1]), np.exp(x[2]))
        p = chance_below(high, model_wind, rule) - chance_below(low, model_wind, rule)
        return -np.mean(np.log(np.maximum(p, CONFIG["learn"]["floor"])))

    start = np.log(CONFIG["learn"]["start"])
    return np.exp(minimize(cost, start, method="Nelder-Mead").x)


def held(low_chance, high_chance, rng):
    """For each level, how often the truth lies in the middle part of the bar. A wind in
    whole knots has a place in the bar only up to a knot, so it is drawn."""
    at = low_chance + rng.random(len(low_chance)) * (high_chance - low_chance)
    return [float(np.mean(np.abs(at - 0.5) < level / 2)) for level in CONFIG["levels"]]


def bars(d, name):
    """The bar learned on every airport but one, and tried on that one."""
    rng = np.random.default_rng(CONFIG["seed"])
    rules = []
    weak = d[name] < CONFIG["weak"]
    parts = {k: ([], []) for k in ("all", "weak", "strong")}
    for p in np.unique(d["place"]):
        test = d["place"] == p
        rule = learn(d["wind"][~test], d[name][~test])
        rules.append(rule)
        for part, here in dict(all=test, weak=test & weak, strong=test & ~weak).items():
            low, high = knots(d["wind"][here])
            m = d[name][here]
            parts[part][0].append([chance_below(x, m, rule) for x in (low, high)])
            parts[part][1].append(
                [norm.cdf((x - m) / (CONFIG["flat"] * m)) for x in (low, high)]
            )
    out = {}
    for part, (wide, flat) in parts.items():
        out[part] = dict(
            learned=held(*np.concatenate(wide, 1), rng),
            flat=held(*np.concatenate(flat, 1), rng),
        )
    return dict(rule=np.mean(rules, 0), rules=rules, levels=CONFIG["levels"], **out)


def leaks(rule):
    """The rate that a leak may have when the model's wind is all we know of the wind, for
    a rate that grows in step with the wind."""
    rows, (low, high) = [], WEATHER["range"]
    for wind in CONFIG["leak"]["winds"]:
        stretch, still, grows = rule
        spread = np.sqrt(still**2 + (grows * wind) ** 2)
        q = rice.ppf([low, 0.5, high], stretch * wind / spread, scale=spread)
        rows.append(dict(wind=wind, rates=CONFIG["leak"]["rate"] * q / wind))
    return rows


# ---- what helps
def helps(d):
    """The error of ways to guess the wind of an airport, each airport in its turn not
    used to set the guess."""
    spots = np.array([PLACES[p]["at"] for p in CONFIG["airports"]])
    lat, lon = spots.T
    away = np.asarray(
        great_circle_distance(lon[:, None], lat[:, None], lon[None], lat[None]) / 1e3
    )
    away = away.copy()
    np.fill_diagonal(away, np.inf)
    table = np.full((len(spots), len(hours())), np.nan)
    table[d["place"], d["hour"]] = d["wind"]
    near = np.argmin(away, 1)
    d = d | dict(near=table[near[d["place"]], d["hour"]])
    good = np.isfinite(d["near"])
    d = {k: v[good] for k, v in d.items()}
    ways = dict(
        nothing=[],
        near=["near"],
        era=["era"],
        fine=["fine"],
        models=["era", "fine"],
        all=["era", "fine", "near"],
    )
    out = {}
    for name, used in ways.items():
        guess = np.zeros(len(d["wind"]))
        for p in np.unique(d["place"]):
            test = d["place"] == p
            # its wind may not teach through its neighbours either
            learn_on = ~test & (near[d["place"]] != p)
            x = np.stack([np.ones(len(guess)), *[d[k] for k in used]], 1)
            guess[test] = (
                x[test]
                @ np.linalg.lstsq(x[learn_on], d["wind"][learn_on], rcond=None)[0]
            )
        out[name] = float(np.sqrt(np.mean((guess - d["wind"]) ** 2)) / d["wind"].mean())
    return dict(ways=out, count=len(d["wind"]), away=[float(a) for a in away.min(1)])


def many_days(d, name):
    """The error of a place's mean wind over some days, one hour a day."""
    rng, out = np.random.default_rng(CONFIG["seed"]), []
    for n in CONFIG["days"]:
        off = []
        for p in np.unique(d["place"]):
            here = np.flatnonzero(
                (d["place"] == p) & (d["hour"] % 24 == CONFIG["hours"][1])
            )
            for _ in range(CONFIG["draws"]):
                k = rng.choice(here, n, replace=False)
                off.append(
                    d[name][k].mean() / max(d["wind"][k].mean(), CONFIG["least"]) - 1
                )
        out.append(float(np.sqrt(np.mean(np.square(off)))))
    places = [
        float(d[name][d["place"] == p].mean() / d["wind"][d["place"] == p].mean())
        for p in np.unique(d["place"])
    ]
    ratio = np.array(places)
    return dict(
        days=CONFIG["days"],
        off=out,
        places=places,
        shared=float(ratio.mean() - 1),
        own=float(ratio.std()),
    )


def maps():
    """Both models and the airports at a few hours."""
    when, out = hours(), []
    for text in CONFIG["shown"]:
        k = int(np.flatnonzero(when == np.datetime64(text, "h"))[0])
        rows = []
        for place in CONFIG["airports"]:
            seen, parts = airport(place), winds_of(place)
            speed, turn = seen["wind"][k], seen["turn"][k]
            ok = np.isfinite(speed) and (np.isfinite(turn) or speed == 0)
            own = [float(v) for v in wind_components(speed, turn)] if speed else [0, 0]
            rows.append(
                dict(
                    place=place,
                    at=PLACES[place]["at"],
                    seen=own if ok else None,
                    **{n: [parts[n][0][k], parts[n][1][k]] for n in ("era", "fine")},
                )
            )
        out.append(dict(when=text, rows=rows))
    return out


if __name__ == "__main__":
    fields, masts = noon(CONFIG["airports"], "airport"), noon(CONFIG["masts"], "mast")
    names = ("era", "fine", "ahead", "both")
    follow = {
        kind: dict(
            places=CONFIG[kind],
            leads=leads(d),
            **{n: alike(d, n)[0] for n in ("era", "fine", "ahead")},
            means={n: alike(d, n)[1] for n in ("era", "fine", "ahead")},
        )
        for kind, d in dict(airports=fields, masts=masts).items()
    }
    bar = {n: bars(fields, n) for n in ("era", "fine", "ahead")}
    save(
        "winds",
        dict(
            count=len(fields["wind"]),
            maps=maps(),
            models={n: against(fields, n) for n in names},
            follow=follow,
            gaps=gaps(),
            bars=bar,
            leaks={n: leaks(b["rule"]) for n, b in bar.items()},
            helps=helps(fields),
            many={n: many_days(fields, n) for n in ("era", "fine")},
        ),
    )
