"""The numbers of tutorial 14.4: summers that are hot and dry at once, their joint return periods, and what a warmer climate does to them.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_hot_and_dry
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from scipy.stats import multivariate_normal, norm
from together import HERE, YEARS, days, range_of, ranks, redraw, stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WHEN = (YEARS - CONFIG["centre"]) / 10  # decades
jax.config.update("jax_enable_x64", True)


def summers():
    """For each year and station the mean of the daily maxima of summer, °C, and the rain of the warm months, mm; nan where too many days are missing. A missing day counts as an average one."""
    out = []
    for kind, scale in (("heat", 1), ("rain", None)):
        when, x = days(kind)
        inside = when.month.isin(CONFIG["months"][kind])
        year, x = when.year.to_numpy()[inside], x[inside]
        table = np.full((len(YEARS), x.shape[1]), np.nan)
        for t, y in enumerate(YEARS):
            now = x[year == y]
            seen = np.isfinite(now).sum(0)
            good = seen >= CONFIG["whole"][kind] * len(now)
            total = np.nansum(now[:, good], 0) * (1 if scale else len(now))
            table[t, good] = total / seen[good]
        out.append(table)
    return out


def lines(y):
    """Each column's straight line in time by least squares, and what it leaves."""
    out, slope = np.full(y.shape, np.nan), np.full(y.shape[1], np.nan)
    for s in range(y.shape[1]):
        good = np.isfinite(y[:, s])
        slope[s], start = np.polyfit(WHEN[good], y[good, s], 1)
        out[good, s] = y[good, s] - slope[s] * WHEN[good] - start
    return out, slope


def together(hot, dry, T, weights):
    """How many times as often as by chance a summer is among the highest 1/T in both, over all stations, with a weight for each year. Chance is what the counts of the two at each station give, since ranks in a short record pass 1 - 1/T in a bit less than 1/T of the years."""
    seen = np.isfinite(hot) & np.isfinite(dry)
    a, b = seen & (hot > 1 - 1 / T), seen & (dry > 1 - 1 / T)
    n, a, b, both = (weights @ v.astype(float) for v in (seen, a, b, a & b))
    return both.sum(-1) / (a * b / np.maximum(n, 1)).sum(-1)


def both_chance(a, b, rho):
    """P(X > a, Y > b) for two standard normal values with correlation ρ."""
    return float(multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([-a, -b]))


def model(heat, root):
    """Heat and the square root of the rain, two normal laws whose means move with time, linked by a correlation."""
    c = CONFIG["prior"]
    at = numpyro.sample(
        "at", dist.Normal(jnp.array(c["at"]), jnp.array(c["at_spread"])).to_event(1)
    )
    drift = numpyro.sample("drift", dist.Normal(0, jnp.array(c["drift"])).to_event(1))
    size = numpyro.sample("size", dist.HalfNormal(jnp.array(c["size"])).to_event(1))
    rho = numpyro.sample("rho", dist.Uniform(-1, 1))
    mean = at + drift * WHEN[:, None][SEEN]
    cov = jnp.outer(size, size) * jnp.array([[1.0, 0.0], [0.0, 1.0]]) + (
        rho * size[0] * size[1]
    ) * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    numpyro.sample(
        "y", dist.MultivariateNormal(mean, cov), obs=jnp.stack([heat, root], 1)
    )


if __name__ == "__main__":
    where = stations()
    heat, rain = summers()
    root = np.sqrt(rain)
    left, warming = lines(heat)
    left_rain, drying = lines(root)
    # both on a scale where high means extreme: hot, and dry
    hot, dry = ranks(left), ranks(-left_rain)
    z = norm.ppf(np.stack([hot, dry]))
    seen = np.isfinite(z).all(0)
    n = seen.sum(0)
    good = n >= CONFIG["least"]
    rho = np.array(
        [
            np.corrcoef(z[0, seen[:, s], s], z[1, seen[:, s], s])[0, 1]
            for s in range(len(n))
        ]
    )
    weights = redraw(CONFIG["seed"])
    rows = []
    for T in CONFIG["periods"]:
        times = lambda w, T=T: together(hot[:, good], dry[:, good], T, w)
        a = norm.ppf(1 - 1 / T)
        rows.append(
            dict(
                period=T,
                times=float(times(np.ones(len(YEARS)))),
                range=range_of(times(weights)).tolist(),
                gaussian=float(
                    np.average(
                        [both_chance(a, a, r) for r in rho[good]], weights=n[good]
                    )
                    * T**2
                ),
            )
        )
        print(rows[-1])
    # --- one station, with its uncertainty ---
    s = where.index.get_loc(CONFIG["station"])
    SEEN = np.isfinite(heat[:, s]) & np.isfinite(rain[:, s])
    chain = MCMC(
        NUTS(model),
        num_chains=4,
        chain_method="vectorized",
        progress_bar=False,
        **CONFIG["chain"],
    )
    chain.run(
        jax.random.key(CONFIG["seed"]),
        jnp.array(heat[SEEN, s]),
        jnp.array(root[SEEN, s]),
    )
    p = {k: np.asarray(v) for k, v in chain.get_samples(group_by_chain=False).items()}
    chain.print_summary()
    keep = np.linspace(0, len(p["rho"]) - 1, CONFIG["kept"]).astype(int)
    p = {k: v[keep] for k, v in p.items()}

    def chances(when, hot_line, dry_line):
        """For each draw the chance in a year that it is hotter than a line, drier than another, and both."""
        t = (when - CONFIG["centre"]) / 10
        a = (hot_line - p["at"][:, 0] - p["drift"][:, 0] * t) / p["size"][:, 0]
        b = (np.sqrt(dry_line) - p["at"][:, 1] - p["drift"][:, 1] * t) / p["size"][:, 1]
        both = [both_chance(x, -y, -r) for x, y, r in zip(a, b, p["rho"], strict=True)]
        return np.stack([norm.sf(a), norm.cdf(b), np.array(both)])

    def told(v):
        return [[float(np.median(x)), *range_of(x).tolist()] for x in v]

    T = CONFIG["asked"]
    a = norm.ppf(1 - 1 / T)
    joint = np.array([both_chance(a, a, -r) for r in p["rho"]])
    events = []
    for y in CONFIG["events"]:
        t = int(y - YEARS[0])
        c = chances(y, heat[t, s], rain[t, s])
        old = chances(CONFIG["then"], heat[t, s], rain[t, s])
        events.append(
            dict(
                year=y,
                heat=float(heat[t, s]),
                rain=float(rain[t, s]),
                hot=told(1 / c[:1])[0],
                dry=told(1 / c[1:2])[0],
                both=told(1 / c[2:])[0],
                either=told([1 / (c[0] + c[1] - c[2])])[0],
                product=told([1 / (c[0] * c[1])])[0],
                then=told(1 / old[2:])[0],
            )
        )
        print(events[-1])
    # what is hot, and what is dry: the 1-in-T lines of the first climate
    m = {k: v.mean(0) for k, v in p.items()}
    t0 = (CONFIG["then"] - CONFIG["centre"]) / 10
    line_hot = float(m["at"][0] + m["drift"][0] * t0 + a * m["size"][0])
    line_dry = float((m["at"][1] + m["drift"][1] * t0 - a * m["size"][1]) ** 2)
    moving = []
    for y in range(int(YEARS[0]), CONFIG["until"] + 1, 5):
        c = chances(y, line_hot, line_dry)
        moving.append(dict(year=y, hot=told(c)[0], dry=told(c)[1], both=told(c)[2]))
    print(line_hot, line_dry, moving[0], moving[-1])
    # --- the same at every station: lines of the first years, and how many pass them ---
    first = (YEARS >= CONFIG["first"][0]) & (YEARS <= CONFIG["first"][1])
    enough = (np.isfinite(heat[first]) & np.isfinite(rain[first])).sum(0) >= CONFIG[
        "enough"
    ]
    up = np.nanquantile(heat[first][:, enough], 1 - 1 / CONFIG["common"], axis=0)
    down = np.nanquantile(rain[first][:, enough], 1 / CONFIG["common"], axis=0)
    have = np.isfinite(heat[:, enough]) & np.isfinite(rain[:, enough])
    share = {
        k: np.where(have, v, 0).sum(1) / have.sum(1)
        for k, v in dict(
            hot=heat[:, enough] > up,
            dry=rain[:, enough] < down,
            both=(heat[:, enough] > up) & (rain[:, enough] < down),
        ).items()
    }
    last = YEARS >= CONFIG["last"]
    print(
        "stations",
        enough.sum(),
        {k: (v[first].mean(), v[last].mean()) for k, v in share.items()},
    )
    out = dict(
        years=YEARS.tolist(),
        rho=np.round(np.where(good, -rho, -9), 3).tolist(),
        count=n.tolist(),
        warming=np.round(warming, 3).tolist(),
        drying=np.round(drying, 3).tolist(),
        times=rows,
        station=dict(
            name=str(where.name.iloc[s]),
            heat=np.round(np.where(SEEN, heat[:, s], -99), 2).tolist(),
            rain=np.round(np.where(SEEN, rain[:, s], -99), 1).tolist(),
            law={k: told(v.reshape(len(v), -1).T) for k, v in p.items()},
            asked=T,
            joint=told([1 / joint])[0],
            either=told([1 / (2 / T - joint)])[0],
            events=events,
            lines=[line_hot, line_dry],
            moving=moving,
        ),
        share={k: np.round(v, 4).tolist() for k, v in share.items()},
        part={
            k: [float(v[first].mean()), float(v[last].mean())] for k, v in share.items()
        },
        stations=int(enough.sum()),
        mean_rho=float(-np.average(rho[good], weights=n[good])),
    )
    print(
        "rho",
        out["mean_rho"],
        np.quantile(-rho[good], [0, 0.1, 0.5, 0.9, 1]),
        "warming",
        np.nanmedian(warming),
        "drying",
        np.nanmedian(drying),
        np.sort(drying)[[0, -1]],
    )
    (HERE / "fits/hot_and_dry.json").write_text(json.dumps(out))
