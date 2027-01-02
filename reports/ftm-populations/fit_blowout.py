"""Tutorial 28.4: the largest leaks. A tail beyond the data, how far it can be carried to
other flights, and what the largest reading says about the largest leak."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm
from looks import all_looks, close_pairs
from machine import HERE, REFERENCE, between, eyes, flights, laws, line, save
from plumes import flights_of, windy_flights
from pyrox_xtreme import gpd_log_prob, gpd_return_level
from scipy.special import expit, ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AXES = [
    np.linspace(a, b, int(n))
    for a, b, n in (CONFIG["grid"][k] for k in ("scale", "shape"))
]
SCALE, SHAPE = (jnp.asarray(v).ravel() for v in np.meshgrid(*AXES, indexing="ij"))


def tail(rates, hours, threshold, key):
    """Draws of the tail above a threshold: how many plumes an hour, and the scale and the
    shape of a generalised Pareto law."""
    over = jnp.asarray(rates[rates > threshold] - threshold)

    @jax.jit
    def fit(over):
        def one(args):
            scale, shape = args
            return gpd_log_prob(over, jnp.exp(scale), shape).sum()

        return jax.lax.map(one, (SCALE, SHAPE), batch_size=512)

    priors = CONFIG["priors"]
    fits = (
        fit(over)
        + norm.logpdf(SCALE, *priors["scale"])
        + norm.logpdf(SHAPE, *priors["shape"])
    )
    k1, k2, k3 = jax.random.split(key, 3)
    n = CONFIG["draws"]
    cell = jax.random.categorical(k1, fits, shape=(n,))
    shift = (jax.random.uniform(k2, (2, n)) - 0.5) * jnp.array(
        [a[1] - a[0] for a in AXES]
    )[:, None]
    return dict(
        threshold=threshold,
        over=len(over),
        pace=np.asarray(jax.random.gamma(k3, len(over) + 0.5, (n,))) / hours,
        scale=np.exp(np.asarray(SCALE[cell] + shift[0])),
        shape=np.asarray(SHAPE[cell] + shift[1]),
    )


def once_in(t, hours):
    """The reading that is passed once in so many hours, for each draw (a column each)."""
    period = jnp.asarray(t["pace"] * np.asarray(hours)[:, None])
    level = t["threshold"] + gpd_return_level(period, t["scale"], t["shape"])
    return np.where(np.asarray(period) > 1, np.asarray(level), np.nan)


def largest_in(t, hours, rng):
    """The largest reading of a campaign of so many hours, a made one for each draw."""
    n = np.maximum(rng.poisson(t["pace"] * hours), 1)
    part = -np.expm1(np.log(rng.random(len(n))) / n)  # above the largest of n
    return t["threshold"] + np.asarray(
        gpd_return_level(jnp.asarray(1 / part), t["scale"], t["shape"])
    )


def words(t):
    return dict(
        threshold=t["threshold"],
        over=t["over"],
        pace=between(t["pace"]),
        scale=between(t["scale"]),
        shape=between(t["shape"]),
        bounded=(t["shape"] < 0).mean(),
    )


def made_pairs(wind, rng):
    """Pairs of looks from the law of `fit_eye.py`, in the winds of the real ones."""
    q = json.loads((HERE / "fits/eye.json").read_text())["best"]
    wind = np.tile(wind, (CONFIG["copies"], 1))
    z = rng.normal(q["mu"], np.exp(q["spread"]), (len(wind), 1))
    sees = expit(q["ceiling"]) * ndtr((z - line(q, wind)) / np.exp(q["blur"]))
    x = z + np.exp(q["misread"]) * rng.normal(size=wind.shape)
    return np.where(rng.random(wind.shape) < sees, np.exp(x), np.nan).T


def second_looks(one, other):
    """What a second look some minutes later reads, by what the first one read. Either look
    of a pair can be the first."""
    a, b = np.r_[one, other], np.r_[other, one]
    saw = np.isfinite(b)
    known = np.isfinite(a)
    a, b, saw = a[known], b[known], saw[known]
    both = saw
    edges = np.array(CONFIG["groups"])
    group = np.digitize(a, edges)
    line_ = np.quantile(a, 1 - CONFIG["top"])
    top = both & (a >= line_)
    part = lambda m: dict(
        looks=int(m.sum()),
        seen=saw[m].mean(),
        first=np.median(a[m & both]),
        second=np.median(b[m & both]),
        ratio=np.median(b[m & both] / a[m & both]),
        middle=np.quantile(b[m & both] / a[m & both], [0.25, 0.75]),
        lower=(b[m & both] < a[m & both]).mean(),
    )
    return dict(
        groups=[part(group == g) for g in range(len(edges) + 1)],
        top=dict(part(a >= line_), line=line_, both=int(top.sum())),
    )


def behind(record, eye, law, rng):
    """Made campaigns from the law of 28.1: the largest reading, the leak behind it, and the
    largest leak that flew under the camera."""
    out = []
    for j in rng.integers(len(law["mu"]), size=CONFIG["draws"]):
        mine = {k: float(v[j]) for k, v in eye.items()}
        leaks = rng.poisson(law["pace"][j] * record.hours)
        wind = np.repeat(record.wind, leaks)
        z = rng.normal(law["mu"][j], np.exp(law["spread"][j]), len(wind))
        chance = expit(mine["ceiling"]) * ndtr(
            (z - line(mine, wind)) / np.exp(mine["blur"])
        )
        seen = rng.random(len(z)) < chance
        x = z[seen] + np.exp(mine["misread"]) * rng.normal(size=seen.sum())
        k = x.argmax()
        out.append([np.exp(x[k]), np.exp(z[seen][k]), np.exp(z.max())])
    reading, leak, largest = np.array(out).T
    return dict(
        reading=between(reading),
        leak=between(leak),
        ratio=between(leak / reading),
        largest=between(largest),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(CONFIG["seed"])
    keys = iter(jax.random.split(jax.random.key(CONFIG["seed"]), 40))
    tables = {y: flights_of(y) for y in ("2019", "2020_2021")} | {
        "2024": windy_flights()
    }
    campaigns = {}
    for name, (plumes, strips) in tables.items():
        rate = plumes.rate.to_numpy(float)
        good = np.isfinite(rate) & (rate > 0)
        campaigns[name] = dict(
            rate=rate[good],
            flight=plumes.flight_id.to_numpy()[good],
            hours=strips.hours.sum(),
            by_flight=strips.groupby("flight_id").hours.sum().to_numpy(),
            sources=plumes.source.nunique() if "source" in plumes else None,
        )
    # 2019 in two halves: every second flight
    c = campaigns["2019"]
    for half, name in enumerate(("2019_even", "2019_odd")):
        mine = c["flight"] % 2 == half
        campaigns[name] = dict(
            rate=c["rate"][mine], hours=c["by_flight"][half::2].sum()
        )
    hours = np.geomspace(*CONFIG["hours"][:2], int(CONFIG["hours"][2]))
    out = dict(hours=hours, campaigns={})
    tails = {}
    for name, c in campaigns.items():
        year = name.split("_e")[0].split("_o")[0]
        t = tails[name] = tail(c["rate"], c["hours"], CONFIG["used"][year], next(keys))
        ordered = np.sort(c["rate"])[::-1]
        out["campaigns"][name] = dict(
            hours=c["hours"],
            plumes=len(ordered),
            largest=ordered[: CONFIG["listed"]],
            tail=words(t),
            level=between(once_in(t, hours).T) if name in CONFIG["used"] else None,
            own=between(largest_in(t, c["hours"], rng)),
        )
        if name in CONFIG["used"]:
            out["campaigns"][name]["thresholds"] = [
                words(tail(c["rate"], c["hours"], u, next(keys)))
                for u in CONFIG["thresholds"]
                if (c["rate"] > u).sum() >= CONFIG["least"]
            ]
    out["forecasts"] = [
        dict(
            learn=a,
            test=b,
            hours=campaigns[b]["hours"],
            range=between(largest_in(tails[a], campaigns[b]["hours"], rng)),
            came=campaigns[b]["rate"].max(),
        )
        for a, b in (
            ("2019_even", "2019_odd"),
            ("2019_odd", "2019_even"),
            ("2019", "2020_2021"),
            ("2019", "2024"),
            ("2020_2021", "2024"),
            ("2024", "2020_2021"),
        )
    ]
    pairs = close_pairs(all_looks())
    # a look without a rate counts as a look that we know nothing of
    sized = pairs[
        ~(pairs.seen & pairs.rate.isna()) & ~(pairs.seen_next & pairs.rate_next.isna())
    ]
    wind = np.log(sized[["wind", "wind_next"]].to_numpy() / REFERENCE)
    out["looks"] = second_looks(sized.rate.to_numpy(), sized.rate_next.to_numpy())
    out["made_looks"] = second_looks(*made_pairs(wind, rng))
    both = sized[sized.seen & sized.seen_next]
    out["twice"] = dict(first=both.rate, second=both.rate_next)
    record, eye = flights(), eyes()
    law = laws(eye, record, next(keys))
    out["behind"] = behind(record, eye, law, rng)
    save("blowout", out)
    r = lambda v: np.round(np.asarray(v, float), 2).tolist()
    for k, v in out["campaigns"].items():
        print(
            k,
            round(v["hours"], 1),
            v["plumes"],
            r(v["largest"][:5]),
            {a: r(b) for a, b in v["tail"].items()},
            "own",
            r(v["own"]),
        )
        for t in v.get("thresholds", []):
            print("    ", {a: r(b) for a, b in t.items()})
        if v["level"] is not None:
            print(
                "   level",
                {
                    round(h): r(v["level"][i])
                    for i, h in enumerate(hours)
                    if i % 10 == 0
                },
            )
    for f in out["forecasts"]:
        print({k: r(v) if not isinstance(v, str) else v for k, v in f.items()})
    for name in ("looks", "made_looks"):
        for g in (*out[name]["groups"], out[name]["top"]):
            print(name, {k: r(v) for k, v in g.items()})
    print({k: r(v) for k, v in out["behind"].items()})
