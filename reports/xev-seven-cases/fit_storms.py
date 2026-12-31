"""Tutorial 24.4: how many gales the NAO sends to the North Sea in a winter, how strong they are, and what a forecast of it is worth. Writes `fits/storms.json`."""

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from cases import ENDS, HERE, save, three
from lows import by_month, columns, fit_rate, fixes, months, passes, spread
from pyrox_xtreme.extraction import decluster_separation
from pyrox_xtreme.primitives import gpd_log_prob, gpd_survival

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
HOUR = np.timedelta64(1, "h")


def winds():
    """The mean wind of each winter hour at the place, m/s, and its direction's eastward part."""
    with np.load(HERE / "data/wind.npz") as kept:
        i = list(kept["places"]).index(CONFIG["place"])
        return kept["time"], kept["speed"][i].astype(float)


def storms(time, speed, line, table):
    """The highest hour of each storm of a winter: peaks above the line, at least two days apart."""
    time = pd.DatetimeIndex(time)
    inside = time.to_period("M").isin(table.index)
    hours = xr.DataArray(np.where(inside, speed, np.nan), coords=dict(time=time), dims="time")
    # each winter alone, since the summers between them are not in the record
    winter = time.year + (time.month > 6)
    peaks = [decluster_separation(hours[winter == w], line, CONFIG["apart"]) for w in np.unique(winter)]
    peaks = xr.concat(peaks, "time").to_series()
    peaks = peaks[peaks > line]
    return pd.DataFrame(dict(time=peaks.index, speed=peaks.to_numpy()))


def sizes(over, nao, rng):
    """Draws of (log scale, effect of the NAO on it, shape) of a generalised Pareto law for the wind above the line."""
    middle, width = np.array(list(CONFIG["prior"].values())).T
    over, nao = jnp.asarray(over), jnp.asarray(nao)

    def density(q):
        scale = jnp.exp(q[:, :1] + q[:, 1:2] * nao)
        fit = gpd_log_prob(over, scale, q[:, 2:]).sum(1)
        return np.asarray(fit - 0.5 * (((q - middle) / width) ** 2).sum(1))

    first = [np.log(over.mean()), 0.0, 0.0]
    return weighted_draws(
        density,
        first,
        np.diag(CONFIG["guess"]) ** 2,
        rng,
        proposed=CONFIG["proposed"],
        kept=CONFIG["draws"],
    )


def rates(table, n, rng):
    """Draws of the coefficients of the rate of 15.3: a level for each month, and the effect of the NAO."""
    return rates_of(columns(table, ["nao"]), n, rng)


def rates_of(x, n, rng):
    """Draws of the coefficients of a rate, a normal law round the best fit."""
    beta, cov = fit_rate(x, n)
    return rng.multivariate_normal(np.asarray(beta), np.asarray(cov), CONFIG["draws"])


def with_years(table, n, rng):
    """The effect of the NAO when the rate may also drift from winter to winter, and the drift in ten winters."""
    decade = (table.winter - table.winter.mean()) / 10
    draws = rates_of(columns(table.assign(decade=decade), ["nao", "decade"]), n, rng)
    return dict(nao=three(np.exp(draws[:, -2])), decade=three(np.exp(draws[:, -1])))


def per_winter(rate, size, height, nao):
    """How many storms above a height a winter brings if the NAO is `nao` in its four months. (draw, …) for heights (…)"""
    scale = np.exp(size[:, 0] + size[:, 1] * nao)
    many = np.exp(rate[:, :-1] + rate[:, -1:] * nao).sum(1)
    over = np.asarray(height, float) - CONFIG["gale"]
    share = np.asarray(gpd_survival(jnp.asarray(over)[..., None], scale, size[:, 2]))
    return (many * share).T


def seen(rate, size, table):
    """What a mean over the months of the record says: the storms above a height in a winter whose NAO nobody knows."""
    x = columns(table, ["nao"])
    many = np.exp(rate @ x.T)  # (draw, month)
    scale = np.exp(size[:, :1] + size[:, 1:2] * table.nao.to_numpy())
    winters = table.winter.nunique()

    def above(height):
        share = np.asarray(gpd_survival(height - CONFIG["gale"], scale, size[:, 2:]))
        return (many * share).sum(1) / winters

    return above


def height_of(above, often):
    """The wind that is passed `often` times a winter, for each draw, by halving."""
    low, high = np.full(CONFIG["draws"], CONFIG["gale"]), np.full(CONFIG["draws"], CONFIG["highest"])
    for _ in range(CONFIG["halvings"]):
        middle = (low + high) / 2
        more = above(middle[:, None]) > often
        low, high = np.where(more, middle, low), np.where(more, high, middle)
    return low


def score(rate, size, table, n, over, of_month, nao=None):
    """log p of each month: its number of storms, and the size of each. (month,), each a mean over the draws"""
    nao = table.nao.to_numpy() if nao is None else nao
    x = columns(table, ["nao"])
    x = np.column_stack([x[:, :-1], nao])
    log = rate @ x.T
    counts = n * log - np.exp(log)
    scale = np.exp(size[:, :1] + size[:, 1:2] * nao[of_month])
    marks = np.asarray(gpd_log_prob(jnp.asarray(over), scale, size[:, 2:]))
    sums = np.zeros_like(counts)
    np.add.at(sums.T, of_month, marks.T)
    middle = lambda v: np.logaddexp.reduce(v, 0) - np.log(len(v))
    return middle(counts), middle(sums), middle(counts + sums)


def hidden(table, n, over, of_month, rng):
    """Every eighth winter hidden at once: nats that the NAO is worth, for the number, the size and both, by winter. And with a forecast in its place."""
    winter = table.winter.to_numpy() - table.winter.min()
    fold = winter % CONFIG["folds"]
    nao, zero = table.nao.to_numpy(), table.assign(nao=0.0)
    gains = np.zeros((3, len(table)))
    may = np.linspace(*CONFIG["may"][:2], CONFIG["may"][2])  # values that the NAO of a month may have
    told = np.zeros((len(table), len(may)))  # log p(month | the NAO is that)
    for k in range(CONFIG["folds"]):
        out = fold == k
        known, there = ~out, ~out[of_month]
        for sign, t in zip((1, -1), (table, zero), strict=True):
            rate = rates(t[known], n[known], rng)
            size, _ = sizes(over[there], t.nao.to_numpy()[of_month[there]], rng)
            scores = score(rate, size, t, n, over, of_month)
            for g, s in zip(gains, scores, strict=True):
                g[out] += sign * s[out]
            if sign < 0:
                continue
            some = slice(None, None, CONFIG["thin"])
            for j, v in enumerate(may):
                at_v = score(rate[some], size[some], t, n, over, of_month, np.full(len(t), v))
                told[out, j] = at_v[2][out]
    # a forecast f of a month, with the correlation r: what comes is N(r f, 1 − r²) round it
    mean, spread = nao.mean(), nao.std()
    z, places = (nao - mean) / spread, (may - mean) / spread

    luck = rng.standard_normal((CONFIG["guesses"], len(z)))  # the same for every skill

    def worth(r):
        f = r * z + np.sqrt(1 - r**2) * luck
        log = -0.5 * (places - r * f[..., None]) ** 2 / max(1 - r**2, CONFIG["least"])
        log -= np.logaddexp.reduce(log, -1)[..., None]
        return float(np.logaddexp.reduce(log + told, -1).sum(1).mean())

    # against somebody who knows which values the NAO takes, but has no forecast
    none = worth(0.0)
    grid = np.linspace(*CONFIG["skill"][:2], CONFIG["skill"][2])
    winters = np.unique(winter)
    # a forecast is made for the mean of a winter, and one month follows this mean only so far
    whole = np.array([nao[winter == w].mean() for w in winters])
    follows = float(np.corrcoef(nao, whole[winter])[0, 1])
    per = np.array([[g[winter == w].sum() for w in winters] for g in gains])
    again = rng.integers(0, len(winters), (CONFIG["redrawn"], len(winters)))
    return dict(
        gains={
            k: [float(p.sum()), *np.quantile(p[again].sum(1), ENDS[1:]).tolist()]
            for k, p in zip(("number", "size", "both"), per, strict=True)
        },
        skill=grid.tolist(),
        by_skill=[worth(r) - none for r in grid],
        forecast=dict(
            follows=follows,
            skill=follows * CONFIG["forecast"],
            gain=worth(follows * CONFIG["forecast"]) - none,
            perfect=worth(follows) - none,
        ),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    table = months()
    time, speed = winds()
    found = storms(time, speed, CONFIG["gale"], table)
    n = by_month(found, table)
    of_month = table.index.get_indexer(found.time.dt.to_period("M"))
    nao = table.nao.to_numpy()
    over = found.speed.to_numpy() - CONFIG["gale"]
    rate = rates(table, n, rng)
    size, worth = sizes(over, nao[of_month], rng)

    lows = passes(fixes(), CONFIG["low_at"])
    lows_n = by_month(lows, table)
    lows_rate = rates(table, lows_n, rng)
    start, end = (np.datetime64(d) for d in CONFIG["event"])
    mine = found[(found.time >= start) & (found.time < end)]
    event = mine.speed.max()
    at = mine.time[mine.speed.idxmax()]
    event_nao = float(table.nao[at.to_period("M")])
    grid = np.linspace(*CONFIG["speeds"][:2], CONFIG["speeds"][2])
    unknown = seen(rate, size, table)
    states = {}
    for s in CONFIG["states"]:
        above = lambda z, s=s: per_winter(rate, size, z, s)
        many = per_winter(rate, size, CONFIG["gale"], s)
        states[f"{s:+.0f}"] = dict(
            storms=three(many),
            lows=three(np.exp(lows_rate[:, :-1] + lows_rate[:, -1:] * s).sum(1)),
            curve=three(above(grid)),
            event=three(1 / above(event)),
            level=three(
                height_of(
                    lambda z, s=s: np.exp(rate[:, :-1] + rate[:, -1:] * s).sum(1)
                    * np.asarray(
                        gpd_survival(
                            z[:, 0] - CONFIG["gale"],
                            np.exp(size[:, 0] + size[:, 1] * s),
                            size[:, 2],
                        )
                    ),
                    1 / CONFIG["period"],
                )
            ),
        )
    plus, minus = (per_winter(rate, size, grid, s) for s in (1.0, -1.0))
    number = np.exp(2 * rate[:, -1])
    reached = (minus > 0).all(0)  # by every draw, also with the NAO at −1
    lines = {}
    for line in CONFIG["others"]:
        other = storms(time, speed, line, table)
        m = by_month(other, table)
        lines[str(line)] = dict(
            storms=len(other), effect=three(np.exp(rates(table, m, rng)[:, -1]))
        )
    winter = table.winter.to_numpy()
    expected = np.exp(rate @ columns(table, ["nao"]).T).mean(0)
    flat = np.exp(rates(table.assign(nao=0.0), n, rng) @ columns(table.assign(nao=0.0), ["nao"]).T).mean(0)
    by = lambda v: np.array([v[winter == w].sum() for w in np.unique(winter)])
    save(
        "storms",
        winters=np.unique(winter).tolist(),
        months=[str(m) for m in table.index],
        nao=nao.tolist(),
        storms=dict(
            time=[t.strftime("%Y-%m-%d %H") for t in found.time],
            speed=found.speed.round(2).tolist(),
            nao=nao[of_month].tolist(),
        ),
        count=n.tolist(),
        lows=lows_n.tolist(),
        event=dict(time=str(at), speed=float(event), nao=event_nao, rank=int((found.speed >= event).sum())),
        worth=worth,
        effect=dict(
            number=three(np.exp(rate[:, -1])),
            lows=three(np.exp(lows_rate[:, -1])),
            size=three(np.exp(size[:, 1])),
            shape=three(size[:, 2]),
            scale=three(np.exp(size[:, 0])),
        ),
        states=states,
        unknown=dict(
            curve=three(np.array([unknown(z) for z in grid]), 1),
            event=three(1 / unknown(event)),
            level=three(height_of(unknown, 1 / CONFIG["period"])),
        ),
        speeds=grid.tolist(),
        ratio=dict(
            both=three(plus[:, reached] / minus[:, reached]),
            number=three(number),
            speeds=grid[reached].tolist(),
        ),
        lines=lines,
        drift=with_years(table, n, rng),
        spread=dict(without=float(spread(by(n), by(flat), rate.shape[1] - 1)), known=float(spread(by(n), by(expected), rate.shape[1]))),
        **hidden(table, n, over, of_month, rng),
    )
