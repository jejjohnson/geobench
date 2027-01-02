"""The numbers of tutorial 29.2: six campaigns over the same square as six snapshots, what
a heavy tail does to a mean, three error bars for one total, and how far a snapshot is from
a year."""

import json

import numpy as np
from flights import (
    CELL,
    CONFIG as FLIGHTS,
    chance,
    filled,
    looks_by_day,
    middle_line,
    numbers,
    read_flights,
    spot,
)
from scipy.stats import norm
from wide import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = (0.05, 0.5, 0.95)
LINE = middle_line()


def ranged(values):
    """The middle and the 90 % range."""
    return [float(v) for v in np.quantile(values, PARTS)]


def read(campaign):
    """Looks by day and place, and the plumes with their day, place, rate and weight."""
    p = campaign["plumes"]
    days, looks, at, day = looks_by_day(campaign["strips"], p)
    rate, wind, known = filled(p)
    row, column, there = spot(p["lat"], p["lon"])
    return dict(
        days=days,
        looks=looks,
        at=at,
        rate=rate,
        doubt=np.where(known, numbers(p["doubt"]), np.nan),
        weight=np.where(rate >= FLIGHTS["cut"], 1 / chance(rate, wind, LINE), 0.0),
        wind=wind,
        known=known,
        row=row,
        column=column,
        there=there,
        day=day,
        hour=np.array([int(t[11:13]) + int(t[14:16]) / 60 for t in p["time"]]),
    )


def total(c, square, drawn=None, rate=None, count=None, weight=None):
    """t/h from a square: each plume's rate over its chance and over the looks at its
    place. With `drawn`, how often each day counts, the places that those days saw tell
    by how much the whole square goes up or down."""
    at = c["there"] & square[c["row"], c["column"]]
    rate = c["rate"] if rate is None else rate
    weight = c["weight"] if weight is None else weight
    part = (rate * weight / 1e3)[at] * (1 if count is None else count[at])
    each = part / c["at"].sum(0)[at]
    if drawn is None:
        return each.sum()
    n = drawn @ c["at"][:, at]
    on = n > 0
    again = part[on] * drawn[c["day"]][at][on] / n[on]
    return each.sum() * again.sum() / each[on].sum() if each[on].sum() > 0 else np.nan


def one_day(c, square, k):
    """t/h from a square by one day's strips, with the mean for places it didn't cover."""
    at = c["there"] & square[c["row"], c["column"]] & (c["day"] == k)
    share = CELL[square & (c["looks"][k] > 0)].sum() / CELL[square].sum()
    if not share > CONFIG["least"]:
        return share, None
    part = (c["rate"] * c["weight"] / 1e3)[at] / c["at"][k, at]
    return share, part.sum() / share


def moves(logs, errors):
    """How much the emission itself moves between campaigns: a spread of the logarithms,
    beyond each campaign's own error, with a flat prior on a grid."""
    grid = np.linspace(*CONFIG["spreads"][:2], int(CONFIG["spreads"][2]))
    wide = grid[:, None] ** 2 + errors**2
    mean = (logs / wide).sum(1) / (1 / wide).sum(1)
    score = -0.5 * (np.log(wide) + (logs - mean[:, None]) ** 2 / wide).sum(1)
    score -= 0.5 * np.log((1 / wide).sum(1))  # the mean is unknown too
    p = np.exp(score - score.max())
    p /= p.sum()
    cumulative = np.cumsum(p)
    return (
        grid,
        p,
        [float(grid[np.searchsorted(cumulative, q)]) for q in PARTS],
        float(mean @ p),
    )


def game(rate, weight, rng):
    """Surveys of a few leaks each, drawn from a list: their means over the true mean."""
    weight = weight / weight.sum()
    true = rate @ weight
    order = np.argsort(rate)[::-1]
    gas = np.cumsum((rate * weight)[order]) / true
    place = np.cumsum(weight[order])
    out = dict(
        mean=float(true),
        middle=float(rate[order][np.searchsorted(place, 0.5)]),
        largest=float(rate.max()),
        count=len(rate),
        top=float(gas[np.searchsorted(place, CONFIG["top"])]),
        draws=[],
    )
    for k in CONFIG["numbers"]:
        games = max(int(CONFIG["games"] * min(1, 100 / k)), 1000)
        drawn = rng.choice(len(rate), (games, k), p=weight)
        means = rate[drawn].mean(1) / true
        bins = np.histogram(means, np.linspace(0, 3, CONFIG["bins"] + 1))[0]
        out["draws"].append(
            dict(
                count=k,
                range=ranged(means),
                below=float((means < 1).mean()),
                bins=(bins / games).tolist(),
            )
        )
    return out


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    held = {k: read(c) for k, c in read_flights()["campaigns"].items()}
    square = np.all([c["looks"].sum(0) > 0 for c in held.values()], 0)
    out = dict(
        square=float(CELL[square].sum()),
        outline=np.round(
            [np.argwhere(square).min(0), np.argwhere(square).max(0)], 1
        ).tolist(),
        campaigns=[],
    )
    for name, c in held.items():
        at = c["there"] & square[c["row"], c["column"]]
        looks = c["looks"].sum(0)
        daily = []
        for k, day in enumerate(c["days"]):
            share, rate = one_day(c, square, k)
            daily.append(dict(day=str(day), share=share, rate=rate))
        n, size = len(c["rate"]), CONFIG["redraws"]
        flown = np.array([d["share"] > 0 for d in daily], float)
        doubt = np.nan_to_num(c["doubt"] / c["rate"], nan=1.0)
        bars = dict(
            # the readings are off, each in its own way, and right on average
            readings=[
                total(c, square, rate=c["rate"] * np.exp(rng.normal(-doubt / 2, 1) * doubt))
                for _ in range(size)
            ],
            # other leaks might have been on, each on its own
            leaks=[
                total(c, square, count=rng.poisson(1.0, n)) for _ in range(size)
            ],
            # other days might have been flown
            days=[
                total(c, square, rng.multinomial(int(flown.sum()), flown / flown.sum()))
                for _ in range(size)
            ],
        )  # fmt: skip
        big = c["rate"] >= CONFIG["worst"]
        out["campaigns"].append(
            dict(
                name=name,
                first=str(c["days"][0]),
                last=str(c["days"][-1]),
                strips=len(read_flights()["campaigns"][name]["strips"]),
                plumes=int(at.sum()),
                unsized=int((at & ~c["known"]).sum()),
                looks=float((looks * CELL)[square].sum() / out["square"]),
                box=float(CELL[looks > 0].sum() / CELL.sum()),
                wind=float(np.median(c["wind"][at])),
                rate=total(c, square),
                seen=total(c, square, weight=np.ones(n)),
                big=total(c, square, weight=c["weight"] * big),
                daily=daily,
                hours=ranged(c["hour"][at]),
                **{k: ranged(np.array(v)[np.isfinite(v)]) for k, v in bars.items()},
                spread=float(
                    np.nanstd(np.log(bars["days"])[np.isfinite(np.log(bars["days"]))])
                ),
            )
        )

    # six snapshots: what moves beyond the days that happened to be flown
    logs = np.log([c["rate"] for c in out["campaigns"]])
    errors = np.array([c["spread"] for c in out["campaigns"]])
    grid, p, spread, mean = moves(logs, errors)
    drawn = rng.choice(grid, CONFIG["games"], p=p)
    own = rng.choice(errors, CONFIG["games"])
    out["moves"] = dict(
        spread=spread,
        middle=float(np.exp(mean)),
        ratio=float(np.exp(logs.max() - logs.min())),
        # truth over what so many snapshots say, if each campaign is like these six
        factor=[
            dict(
                count=k,
                range=ranged(
                    np.exp(
                        rng.standard_normal(CONFIG["games"])
                        * np.sqrt((drawn**2 + own**2) / k)
                    )
                ),
            )
            for k in CONFIG["more"]
        ],
        # without what moves between campaigns
        alone=float(np.exp(norm.ppf(PARTS[-1]) * np.median(errors))),
    )
    logs_in = [np.log(c["rate"]) for c in out["campaigns"] if "2021" in c["name"]]
    out["same_year"] = float(np.exp(abs(logs_in[0] - logs_in[1])))

    # the game: a survey that meets only so many leaks of the example's list, or so many
    # sites of the ground teams' basin, most of which leak next to nothing
    c = held[CONFIG["example"]]
    n = c["at"].sum(0)
    at = c["there"] & (n > 0) & (c["rate"] >= FLIGHTS["cut"])
    with np.load(HERE / "data/ground.npz") as file:
        sites = file["team_one"].astype(float)
    out["games"] = dict(
        leaks=game(c["rate"][at], (c["weight"] / np.maximum(n, 1))[at], rng),
        sites=game(sites, np.ones(len(sites)), rng),
    )
    (HERE / "fits/snapshots.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
