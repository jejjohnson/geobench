"""Tutorial 24.2: how rare the rain of Turís was in October 2024, with it and without it in the data, at one gauge and in a whole network. Writes `fits/rain.json`."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from cases import ENDS, HERE, save, three
from pyrox_xtreme.primitives import gpd_icdf, gpd_log_prob, gpd_survival

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
FIT = CONFIG["fit"]
MIDDLE, WIDTH = np.array([PRIOR[k] for k in ("scale", "autumn", "shape")]).T


def read():
    """The wettest day of each month at each gauge, and which one is the event."""
    table = pd.read_csv(HERE / "data/rain.csv", dtype={"station_id": str})
    table = table.rename(columns={"precipitation_max": "top"})
    y, m = CONFIG["event"]
    table["event"] = (table.year == y) & (table.month == m) & (table.station_id == CONFIG["gauge"])
    table["autumn"] = table.month.isin(CONFIG["autumn"])
    return table


def lined(table, use, share=CONFIG["share"]):
    """The record with the line of each gauge: the height that a `share` of its months in use stay below. The event never moves its own line."""
    lines = table[use & ~table.event].groupby("station_id").top.quantile(share)
    line = table.station_id.map(lines)
    return table.assign(use=use, line=line, over=table.top / line - 1)


def each(q, over, autumn):
    """log p of each excess, in units of its line: a generalised Pareto law whose scale is larger in autumn. q = (log σ, what autumn adds, ξ)"""
    return gpd_log_prob(over, jnp.exp(q[0] + q[1] * autumn), q[2])


def summed(q, data):
    """Σ log p of the excesses in use, less log P(somebody looks) when that is told."""
    logs = each(q, data["over"], data["autumn"])
    reason = jnp.log(gpd_survival(data["asked"], jnp.exp(q[0] + q[1]), q[2]))
    return jnp.where(data["use"], logs, 0.0).sum() - data["told"] * reason


def density(q, data):
    """log posterior, with each excess counted `vote` times."""
    prior = -0.5 * (((q - MIDDLE) / data["width"]) ** 2).sum()
    return data["vote"] * summed(q, data) + prior


densities = jax.jit(lambda points, data: jax.lax.map(lambda q: density(q, data), points, batch_size=FIT["batch"]))


@jax.jit
def climbed(data):
    """The top of the posterior by Newton's method with a halving line search, and its curvature."""
    loss = lambda q: -density(q, data)
    sizes = 0.5 ** jnp.arange(FIT["halvings"])

    def step(q, _):
        move = jnp.linalg.solve(jax.hessian(loss)(q), jax.grad(loss)(q))
        found = jax.vmap(lambda s: loss(q - s * move))(sizes)
        return q - sizes[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))] * move, None

    q, _ = jax.lax.scan(step, jnp.asarray(MIDDLE), None, length=FIT["steps"])
    return q, jax.hessian(loss)(q)


@jax.jit
def counted(q, data):
    """How much one excess counts, since neighbours share their storms: the curvature of the sum against the scatter of the years' slopes (Chandler and Bate, 2007)."""
    logs = lambda q: jnp.where(data["use"], each(q, data["over"], data["autumn"]), 0.0)
    slopes = jax.jacfwd(lambda q: jax.ops.segment_sum(logs(q), data["year"], data["years"].size))(q)
    slopes = jnp.where(data["years"][:, None], slopes - slopes.sum(0) / data["years"].sum(), 0.0)
    bend = -jax.hessian(lambda q: logs(q).sum())(q)
    return 3 / jnp.trace(jnp.linalg.solve(bend, slopes.T @ slopes))


def fitted(table, rng, news=None, width=None):
    """Draws of the three numbers.

    With `news`, the event is in the fit, and the likelihood is divided by the chance
    that it passes `news` mm: the reason why anybody looked.
    """
    use = (table.use & (table.over > 0)).to_numpy()
    first = table.year.min()
    there = np.isin(np.arange(first, table.year.max() + 1), table.year[table.use])
    line = float(table[table.event].line.iloc[0])
    data = dict(
        over=jnp.asarray(np.where(use, table.over, 1.0)),
        autumn=jnp.asarray(table.autumn.to_numpy(float)),
        year=jnp.asarray((table.year - first).to_numpy()),
        years=jnp.asarray(there),
        use=jnp.asarray(use),
        asked=(news or 2 * line) / line - 1,
        told=float(news is not None),
        width=jnp.asarray([*WIDTH[:2], width or WIDTH[2]]),
        vote=1.0,
    )
    q, _ = climbed(data)
    data["vote"] = min(float(counted(q, data)), 1.0)
    q, curve = climbed(data)
    draws, worth = weighted_draws(
        lambda p: densities(jnp.asarray(p), data),
        np.asarray(q),
        np.asarray(jnp.linalg.inv(curve)),
        rng,
        proposed=FIT["proposed"],
        kept=CONFIG["draws"],
    )
    return draws, dict(worth=worth, vote=data["vote"], excesses=int(use.sum()))


def often(table):
    """How many months of autumn and of the rest of the year pass the line of a gauge, a year."""
    table = table[table.use]
    wet = table.over > 0
    return [
        months * float(wet[table.autumn == a].mean())
        for a, months in ((True, len(CONFIG["autumn"])), (False, 12 - len(CONFIG["autumn"])))
    ]


def chance(draws, rate, height, line):
    """How often a year passes a height at a gauge with a line, for each draw. (…, draw)"""
    over = jnp.asarray(np.asarray(height, float) / line - 1)[..., None]
    out = 0.0
    for many, add in zip(rate, (draws[:, 1], 0.0), strict=True):
        out = out + many * np.asarray(gpd_survival(over, jnp.exp(draws[:, 0] + add), draws[:, 2]))
    return -np.expm1(-out)


def level(draws, rate, period, line):
    """The height that a year passes with a chance of 1 / period, for each draw, by halving."""
    low, high = np.full(len(draws), line), np.full(len(draws), CONFIG["highest"])
    for _ in range(CONFIG["halvings"]):
        middle = np.sqrt(low * high)
        over = middle / line - 1
        total = sum(
            many * np.asarray(gpd_survival(jnp.asarray(over), jnp.exp(draws[:, 0] + add), draws[:, 2]))
            for many, add in zip(rate, (draws[:, 1], 0.0), strict=True)
        )
        more = -np.expm1(-total) > 1 / period
        low, high = np.where(more, middle, low), np.where(more, high, middle)
    return np.sqrt(low * high)


def told(table, draws, about):
    """What a fit says of the event and of the 100-year level at its gauge."""
    event = table[table.event].iloc[0]
    height, line = float(event.top), float(event.line)
    rate = often(table)
    p = chance(draws, rate, height, line)
    return about | dict(
        line=line,
        scale=three(np.exp(draws[:, 0])),
        autumn=three(np.exp(draws[:, 1])),
        shape=three(draws[:, 2]),
        rate=rate,
        period=three(1 / np.maximum(p, CONFIG["least"])),
        mean_period=float(1 / p.mean()),
        level=three(level(draws, rate, CONFIG["period"], line)),
    )


def network(table, draws, rate):
    """What the network is worth: if its gauges were strangers, some gauge of N would pass its own rare height with 1 − (1 − p)^N."""
    now = table[table.use & table.year.between(*CONFIG["near"])]
    tops = now.pivot_table(index="year", columns="station_id", values="top", aggfunc="max")
    lines = now.groupby("station_id").line.first()
    p = np.array([chance(draws, rate, tops[g].to_numpy(), lines[g]).mean(1) for g in tops]).T
    p = np.where(tops.notna(), p, 1.0)
    gauges = tops.notna().sum(1).to_numpy()
    out = []
    for T in CONFIG["passed"]:
        some = (p < 1 / T).any(1)
        out.append(dict(period=T, years=int(some.sum()), of=len(some), gauge_years=int((p < 1 / T).sum())))
    return dict(gauges=int(gauges.max()), gauge_years=int(gauges.sum()), passed=out, years=tops.index.tolist(), least=p.min(1).tolist())


def hidden(table, rng):
    """Every eighth year hidden at once: how many gauge-years pass their 1-in-10 and 1-in-100 heights, with ranges from years drawn again."""
    turn = (table.year - table.year.min()) % CONFIG["folds"]
    whole = table.groupby(["station_id", "year"]).top.transform("size") == 12
    rows = []
    for k in range(CONFIG["folds"]):
        some = lined(table, (turn != k) & ~table.event)
        draws, _ = fitted(some, rng)
        tops = some[(turn == k) & whole].groupby(["station_id", "year"]).agg(top=("top", "max"), line=("line", "first")).reset_index()
        rows.append(tops.assign(p=chance(draws, often(some), tops.top, tops.line).mean(-1)))
    rows = pd.concat(rows)
    years = np.unique(rows.year)
    again = rng.integers(0, len(years), (CONFIG["redrawn"], len(years)))
    out = dict(gauge_years=len(rows))
    for T in CONFIG["passed"]:
        by = rows.assign(passed=rows.p < 1 / T).groupby("year").passed.agg(["sum", "size"]).to_numpy()
        shares = by[again, 0].sum(1) / by[again, 1].sum(1)
        out[str(T)] = dict(share=float(by[:, 0].sum() / by[:, 1].sum()), ends=three(shares), count=int(by[:, 0].sum()))
    return out


def made(rng):
    """Records with a known law that somebody studies because of their last storm: the event in the fit, left out, or in with the reason why it's there."""
    o = CONFIG["made"]
    n, xi = o["storms"], o["shape"]
    news = float(gpd_icdf(1 - 1 / (o["once"] * n), o["scale"], xi))
    u = rng.random((o["records"], n))
    u[:, -1] = 1 - rng.random(o["records"]) / (o["once"] * n)  # the last one passes `news`
    y = np.asarray(gpd_icdf(jnp.asarray(u), o["scale"], xi))
    scale, shape = (np.linspace(*o[k][:2], o[k][2]) for k in ("scales", "shapes"))
    s, k = (jnp.asarray(a.ravel()) for a in np.meshgrid(scale, shape, indexing="ij"))
    prior = -0.5 * ((k - MIDDLE[2]) / WIDTH[2]) ** 2 - 0.5 * (jnp.log(s / o["scale"]) / WIDTH[0]) ** 2 - jnp.log(s)
    reason = jnp.log(gpd_survival(news, s, k))
    rare = float(gpd_icdf(1 - 1 / (o["once"] * n), o["scale"], xi))

    @partial(jax.vmap, in_axes=(0,))
    def one(y):
        logs = gpd_log_prob(y[:, None], s, k)
        logs = jnp.where(jnp.isfinite(logs), logs, -jnp.inf)
        out = []
        for total in (logs.sum(0), logs[:-1].sum(0), logs.sum(0) - reason):
            w = jax.nn.softmax(jnp.nan_to_num(total + prior, nan=-jnp.inf))
            p = gpd_survival(rare, s, k)  # the chance of what makes news, truly 1 / (once · n)
            order = jnp.argsort(p)
            c = jnp.cumsum(w[order])
            ends = p[order][jnp.searchsorted(c, jnp.array([ENDS[1], ENDS[0], ENDS[2]]))]
            out.append(jnp.append(ends, w @ p))
        return jnp.array(out)

    got = np.asarray(one(jnp.asarray(y))) * o["once"] * n  # over the truth
    return {
        name: dict(
            times=float(np.median(got[:, j, 3])),
            middle=float(np.median(got[:, j, 1])),
            held=float(((got[:, j, 0] <= 1) & (got[:, j, 2] >= 1)).mean()),
        )
        for j, name in enumerate(("inside", "left_out", "reason"))
    }


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    table = read()
    all_of = np.ones(len(table), bool)
    then = (table.year <= CONFIG["before"]).to_numpy()
    versions = dict(
        inside=lined(table, all_of),
        left_out=lined(table, ~table.event),
        before=lined(table, then),
    )
    fits, kept = {}, {}
    ways = [(name, some, {}) for name, some in versions.items()]
    ways += [(f"news_{news:.0f}", versions["inside"], dict(news=news)) for news in CONFIG["news"]]
    ways += [("wide", versions["inside"], dict(width=CONFIG["wide"])), ("wide_before", versions["before"], dict(width=CONFIG["wide"]))]
    for name, some, how in ways:
        kept[name], about = fitted(some, rng, **how)
        fits[name] = told(some, kept[name], about)
    lines = {
        str(share): {
            name: told(some, *fitted(some, rng))
            for name, some in (("inside", lined(table, all_of, share)), ("before", lined(table, then, share)))
        }
        for share in CONFIG["others"]
    }
    table = versions["inside"]
    event = table[table.event].iloc[0]
    height, line = float(event.top), float(event.line)
    grid = np.geomspace(*CONFIG["heights"][:2], CONFIG["heights"][2])
    rate = {k: often(v) for k, v in versions.items()}
    # the city, whose own record has 76 years
    town = table[table.station_id == CONFIG["city"]]
    city_line = float(town.line.iloc[0])
    gauges = table.groupby("station_id").agg(
        name=("name", "first"), lat=("lat", "first"), lon=("lon", "first"), months=("top", "size"), line=("line", "first"), top=("top", "max")
    )
    y, m = CONFIG["event"]
    that = table[(table.year == y) & (table.month == m)].set_index("station_id").top
    p_now = chance(kept["before"], rate["before"], height, fits["before"]["line"])
    save(
        "rain",
        event=dict(height=height, line=line, second=float(np.sort(table.top)[-2])),
        months=len(table),
        gauges=[
            dict(id=i, name=r["name"].title(), lat=r.lat, lon=r.lon, months=int(r.months), line=float(r.line), top=float(r.top), event=float(that[i]) if i in that else None)
            for i, r in gauges.iterrows()
        ],
        own=[
            dict(year=int(r.year), month=int(r.month), top=float(r.top))
            for r in table[table.station_id == CONFIG["gauge"]].itertuples()
        ],
        by_month=[
            dict(month=k, over=int((table[table.month == k].over > 0).sum()), months=int((table.month == k).sum()))
            for k in range(1, 13)
        ],
        fits=fits,
        lines=lines,
        heights=grid.tolist(),
        curves={k: three(1 / np.maximum(chance(kept[k], rate[k], grid, fits[k]["line"]), CONFIG["least"]), 1) for k in versions},
        excess=np.sort(table[table.over > 0].over.to_numpy()).tolist(),
        city={
            k: dict(level=three(level(kept[k], rate[k], CONFIG["period"], city_line)), top=float(town.top.max()))
            for k in versions
        },
        network=network(versions["left_out"], kept["left_out"], rate["left_out"]) | dict(
            due_before=three(p_now),
        ),
        hidden=hidden(read(), rng),
        made=made(rng),
    )
