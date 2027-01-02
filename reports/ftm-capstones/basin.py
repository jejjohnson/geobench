"""One square of 40 km and everything that has looked at it: each reading with its
errors, split into what is new at each look, what the instrument always has wrong, and
the season it came in; and the one fit that all of them go into."""

import sys
from collections import Counter
from datetime import datetime
from itertools import product

import numpy as np
from scipy.stats import norm
from shelf import REPORTS

from geobench.tutorials.settings import read_settings


sys.path += [str(REPORTS / "ftm-across-scales"), str(REPORTS / "ftm-basin-total")]

import field as chapter  # isort: skip
import fit_snapshots as flown  # isort: skip
from field import (
    ALONG,
    COLUMNS,
    DEGREE,
    ROWS,
    SOUTH,
    WEST,
    on_squares,
    read_sites,
    winds,
)  # isort: skip


from fit_joint import CONFIG as JOINT, named, split, start, together, wide_looks  # isort: skip
from fit_views import tanager  # isort: skip
from flights import GRID, chance as plane_chance, filled, middle_line, read_flights  # isort: skip


CONFIG = read_settings(__file__)
BOX = CONFIG["box"]  # south, north, west, east
N = ROWS * COLUMNS


def inside(lat, lon):
    south, north, west, east = BOX
    return (lat > south) & (lat < north) & (lon > west) & (lon < east)


def squares():
    """Which of chapter 30's small squares lie in the box."""
    row, column = np.divmod(np.arange(N), COLUMNS)
    step = chapter.SMALL
    return inside(SOUTH + (row + 0.5) * step, WEST + (column + 0.5) * step)


MINE = squares()


def squares_at():
    """The middles of the small squares in the box, km."""
    row, column = np.divmod(np.flatnonzero(MINE), COLUMNS)
    step = chapter.SMALL
    return chapter.km(SOUTH + (row + 0.5) * step, WEST + (column + 0.5) * step).tolist()


def degrees(at):
    return SOUTH + at[:, 1] / DEGREE, WEST + at[:, 0] / ALONG


# ---- the quarters of a year that somebody looked in
def quarter(day):
    """The quarter of a day, counted from year 0."""
    year, month = (int(v) for v in str(day)[:7].split("-"))
    return 4 * year + (month - 1) // 3


def several(name):
    """Equal parts for the quarters in which an instrument looked, from the settings."""
    day, count = CONFIG["quarters"][name]
    return {quarter(day) + k: 1 / count for k in range(count)}


# ---- the readings: a total in t/h, and its errors in the logarithm
def reading(name, parts, value, chance, quarters, maker, alike=0.0):
    """`parts`: how much of the large leaks and of the small gas an instrument sees.
    `chance` is new in each look, `quarters` has the share of the looks in each quarter
    of a year, and `alike` is how little we know whether the places it saw are like
    ours."""
    return dict(
        name=name,
        parts=[float(v) for v in parts],
        value=float(value),
        chance=float(chance),
        quarters={int(k): float(v) for k, v in quarters.items()},
        alike=float(alike),
        maker=maker,
    )


def plane(rng):
    """Six campaigns of the plane. What it saw stands for the part of the box that it
    flew over, by the gas that chapter 30's rule gives to the sites there."""
    square = inside(GRID[1], GRID[0])
    sites, gas = read_sites()
    fine = chapter.square(chapter.km(GRID[1], GRID[0]))
    cells = np.bincount(fine[fine >= 0], minlength=N)
    heavy = np.where(
        fine >= 0, (on_squares(sites, chapter.leaky(gas)) / cells)[fine], 0
    )
    given = read_flights()
    out = []
    for name, campaign in (given["campaigns"] | {"May 2024": given["survey"]}).items():
        c = flown.read(campaign)
        there = square & (c["looks"].sum(0) > 0)
        share = heavy[there].sum() / heavy[square].sum()
        days = len(c["days"])
        draws = rng.multinomial(days, np.ones(days) / days, CONFIG["redraws"])
        again = [flown.total(c, there, d.astype(float)) for d in draws]
        at = c["there"] & there[c["row"], c["column"]] & (c["weight"] > 0)
        seen = (c["rate"][at] / c["at"].sum(0)[at]).sum() / 1e3
        value = flown.total(c, there) / share
        row = reading(
            f"plane, {name}",
            (1, 0),
            value,
            np.nanstd(np.log(np.maximum(again, CONFIG["floor"]))),
            {quarter(np.datetime64(datetime.strptime(name, "%B %Y"))): 1},
            "plane",
        )
        out.append(
            row
            | dict(
                seen=seen / share, plumes=int(at.sum()), covered=float(share), days=days
            )
        )
    return out


def sharp(rng):
    """Tanager-1: the leaks it found, over the looks at their place and over the share
    of the large gas that it finds."""
    t = tanager()
    sites, gas = read_sites()
    prior = start(sites, gas)
    (speeds, _), _ = winds(rng, JOINT["afternoons"])
    _, share, _ = named(0.0, speeds, 1.0, prior[0][:N])
    m = inside(*degrees(t["at"]))
    gas = (t["rate"] / t["n"])[m]
    found = gas.sum()
    count = rng.poisson(1.0, (CONFIG["redraws"], m.sum()))  # finds come one by one
    row = reading(
        "Tanager-1",
        (1, 0),
        found / share,
        np.std(np.log(count @ gas)),
        several("tanager"),
        "tanager",
    )
    return row | dict(
        seen=found,
        share=float(share),
        plumes=int(m.sum()),
        looks=float(t["each"][MINE].mean()),
    )


def listed():
    """The share of the large leaks' gas in those that MethaneSAT's authors list one by
    one and take out of its map, as the plane's spring of 2024 has it."""
    p = read_flights()["survey"]["plumes"]
    rate, wind, _ = filled(p)
    m = inside(np.array(p["lat"]), np.array(p["lon"])) & (rate >= CONFIG["cut"])
    gas = rate[m] / plane_chance(rate[m], wind[m], middle_line())
    return gas[rate[m] > CONFIG["listed"]].sum() / gas.sum()


def area():
    """MethaneSAT: the mean of its pictures of the box."""
    with np.load(REPORTS / "ftm-across-scales/data/methanesat.npz") as f:
        rate, when = f["rate"][:, MINE], f["time"]
    some = np.isfinite(rate).mean(1)
    use = some > CONFIG["covered"]
    each = np.nansum(rate[use], 1) / some[use]
    error = each.std(ddof=1) / each.mean() / np.sqrt(len(each))
    mine = np.nan_to_num(np.nanmean(rate[use], 0))
    return reading(
        "MethaneSAT",
        (1 - listed(), 1),
        each.mean(),
        error,
        {k: n / len(each) for k, n in Counter(map(quarter, when[use])).items()},
        "methanesat",
    ) | dict(
        pictures=each.tolist(),
        days=[str(d)[:10] for d in when[use]],
        map=mine.tolist(),
        squares=squares_at(),
    )


def weighed(data, prior):
    """What a mapper alone says of the box's total: the estimate after its looks, with
    the belief taken out again. Gives the middle and its error, t/h."""

    def whole(x, solid):
        e, cov, _ = split(x, solid)
        return e[MINE].sum(), cov[np.ix_(MINE, MINE)].sum()

    (m0, v0), (m1, v1) = (
        whole(*prior),
        whole(*together({"globe": data}, prior, offsets=False)),
    )
    v = 1 / (1 / v1 - 1 / v0)
    return v * (m1 / v1 - m0 / v0), np.sqrt(v)


def loose():
    """A belief about the squares that says little about the box's total."""
    sites, gas = read_sites()
    mean, cov = start(sites, gas)
    m = np.r_[mean[:N], np.zeros(N)], np.r_[np.zeros(N), mean[N : 2 * N]]
    cov = cov.copy()
    for part in m:
        cov[: 2 * N, : 2 * N] += CONFIG["loose"] ** 2 * np.outer(part, part)
    return mean, cov


def globe():
    """TROPOMI's year."""
    a, b = wide_looks()
    back = JOINT["real"]["back"]["globe"]
    middle, error = weighed((a * back**2, b * back), loose())
    return reading(
        "TROPOMI",
        (1, 1),
        middle,
        error / middle,
        several("tropomi"),
        "tropomi",
    )


def ground():
    """The small sites: how many stand in the box and how much gas they make, times what
    teams on the ground found at such sites all over the Permian."""
    with np.load(REPORTS / "ftm-basin-total/data/ground.npz") as f:
        g = dict(f)
    m = inside(g["site_lat"], g["site_lon"])
    first = int(np.flatnonzero(g["team_edges"] == CONFIG["cut"])[0])
    team = g["team_gas"][:, : first + 1].sum(1)
    by = np.array(
        [m.sum() / g["team_count"][0].sum(), g["site_gas"][m].sum() / g["gas_area"]]
    )
    value = np.sqrt(by.prod()) * np.median(team)
    alike = abs(np.diff(np.log(by)))[0] / 2
    return reading(
        "small sites, by teams",
        (0, 1),
        value,
        np.std(np.log(team)),
        {},  # of many seasons and places, so none of them counts
        "teams",
        alike,
    ) | dict(sites=int(m.sum()), by=(by * np.median(team)).tolist())


# ---- the one fit
LARGE, SMALL = (
    np.linspace(*np.log(CONFIG["grid"][k][:2]), CONFIG["grid"][k][2])
    for k in ("large", "small")
)
SPREADS = np.linspace(*CONFIG["grid"]["spread"])


def parts_of(rows):
    """The share of each reading's looks in each quarter that anybody looked in. Two
    instruments that came in the same quarter saw the same season."""
    some = sorted({k for r in rows for k in r["quarters"]})
    return np.array([[r["quarters"].get(k, 0) for k in some] for r in rows]).reshape(
        len(rows), -1
    )


def lean(rows):
    """A season scatters around the mean, so its logarithm lies below it: by how much,
    for each reading, in units of the spread squared."""
    return (parts_of(rows) ** 2).sum(1) / 2


def errors(rows, spread, without=(), broken=(), rules=CONFIG):
    """The covariance of all readings in the logarithm. `without` names links that are
    taken as perfect, `broken` the instruments that are off by much more than usual."""
    chance, alike = (np.array([r[k] for r in rows]) for k in ("chance", "alike"))
    makers = np.array([r["maker"] for r in rows])
    cov = np.diag(chance**2 * ("looks" not in without) + CONFIG["least"] ** 2)
    cov += np.diag(alike**2 * ("alike" not in without))
    if "seasons" not in without:
        part = parts_of(rows)
        cov += spread**2 * part @ part.T
    for maker, own in rules["own"].items():
        if maker not in without:
            m = makers == maker
            own = own * rules["broken"]["times"] if maker in broken else own
            cov += own**2 * np.outer(m, m)
    return cov


def expected(rows, large, small):
    """What each reading should be over many seasons, ln t/h, for the large leaks and
    the small gas."""
    with np.errstate(divide="ignore"):
        parts = np.log([r["parts"] for r in rows])
    return np.stack([np.logaddexp(a + large, b + small) for a, b in parts], -1)


def states(rows, rules=CONFIG):
    """Every way in which instruments may be broken, and its chance before any look."""
    makers = sorted({r["maker"] for r in rows})
    odds = rules["broken"]["chance"]
    for some in product((False, True), repeat=len(makers)):
        chance = np.prod([odds if on else 1 - odds for on in some])
        if chance:
            yield tuple(m for m, on in zip(makers, some, strict=True) if on), chance


def belief(large, small, rules=CONFIG):
    """How likely a pair of totals is before any look."""
    return sum(
        norm.logpdf(axis, *rules["belief"][name])
        for axis, name in ((large, "large"), (small, "small"))
    )


def combine(
    rows, spreads=SPREADS, without=(), sturdy=False, rules=CONFIG, hide=None, rng=None
):
    """The chance of each spread of the seasons and each pair of totals, on a grid, and
    the chance that each instrument is broken. With `sturdy` none can be. `rules` may
    hold other guesses about the instruments than ours. With `hide`, the number of a
    reading that the fit must not see, it gives draws of what that one should say."""
    large, small = np.meshgrid(LARGE, SMALL, indexing="ij")
    off = np.log([r["value"] for r in rows]) - expected(rows, large, small)
    flat = off.reshape(-1, len(rows))
    seen = np.arange(len(rows)) != hide
    base, low = belief(large, small, rules).ravel(), lean(rows)
    ways = [((), 1.0)] if sturdy else list(states(rows, rules))
    logs, says = [], []
    for broken, chance in ways:
        for s in spreads:
            now = (flat + s**2 * low)[:, seen]
            every = errors(rows, s, without, broken, rules)
            cov = every[np.ix_(seen, seen)]
            keep, (_, size) = np.linalg.inv(cov), np.linalg.slogdet(cov)
            fit = ((now @ keep) * now).sum(1)
            before = np.log(chance) + norm.logpdf(s, 0, CONFIG["usual"])
            logs.append(base - fit / 2 - size / 2 + before)
            if hide is not None:
                # what the others have wrong says what this one has wrong too
                pull = keep @ every[seen, hide]
                left = every[hide, hide] - every[hide, seen] @ pull
                says.append((now @ pull - s**2 * low[hide], np.sqrt(left)))
    logs = np.stack(logs)
    p = np.exp(logs - logs.max())
    p /= p.sum()
    if hide is not None:
        way, cell = np.divmod(
            rng.choice(p.size, CONFIG["draws"], p=p.ravel()), p.shape[1]
        )
        middle = expected([rows[hide]], large, small).ravel()[cell]
        middle += np.stack([m for m, _ in says])[way, cell]
        noise = np.array([v for _, v in says])[way] * rng.standard_normal(len(way))
        return np.exp(middle + noise)
    p = p.reshape(len(ways), len(spreads), *large.shape)
    way = p.sum((1, 2, 3))
    off = {
        m: float(sum(w for (b, _), w in zip(ways, way, strict=True) if m in b))
        for m in {r["maker"] for r in rows}
    }
    return p.sum(0), off


def draws(p, rng, count=None, spreads=SPREADS):
    """Draws of the large leaks, the small gas (t/h) and the seasons' spread."""
    k = rng.choice(p.size, count or CONFIG["draws"], p=p.ravel())
    s, i, j = np.unravel_index(k, p.shape)
    half = lambda g: (g[1] - g[0]) * (rng.random(len(k)) - 0.5)
    return np.exp(LARGE[i] + half(LARGE)), np.exp(SMALL[j] + half(SMALL)), spreads[s]


def readings(rng):
    return [*plane(rng), sharp(rng), area(), globe(), ground()]
