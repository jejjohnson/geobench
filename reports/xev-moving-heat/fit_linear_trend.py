"""Tutorial 8.1: the location of Seville's yearly maxima moves along a straight line. What the slope is under several priors, where to put the origin, what happens to the 100-year level, how many years a slope needs to show, and who predicts the next year better. Writes `fits/linear_trend.json`."""

import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from laws import CONFIG as LAWS, ENDS
from moving import HERE, ahead, posterior, quantiles, told, worth
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_icdf
from trends import PRIOR, chance, decades, later_years, level, numbers, record, straight

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jax.random.key(CONFIG["seed"])
PERIOD, SD = LAWS["period"], CONFIG["slope_sd"]


def under(years, y, sd):
    """The posterior with one prior on the slope, and what it says about years to come."""
    origin = years.mean()
    draws, w = posterior(
        jnp.asarray(y), straight(years, origin, sd), CONFIG["draws"], KEY
    )
    at = lambda year: decades(year, origin)
    said = dict(
        worth=float(worth(w)),
        slope=told(draws[:, 1], w),
        up=float((w * (draws[:, 1] > 0)).sum()),
        middle=told(draws[:, 0], w),
        scale=told(jnp.exp(draws[:, 2]), w),
        shape=told(draws[:, 3], w),
        level={str(t): told(level(PERIOD, draws, at(t)), w) for t in CONFIG["asked"]},
        hot={
            str(t): told(chance(CONFIG["hot"], draws, at(t)), w)
            for t in CONFIG["asked"]
        },
    )
    return said, draws, w


def curves(years, draws, w):
    """Return levels for each year from the first of the record to the last that is asked for."""
    span = np.arange(years[0], CONFIG["asked"][-1] + 1)
    x = jnp.asarray(decades(span, years.mean()))
    each = lambda T: jax.vmap(lambda u: level(T, draws, u), out_axes=1)(x)
    place = jax.vmap(lambda u: numbers(draws, u)[0], out_axes=1)(x)
    return dict(
        years=span.tolist(),
        location=told(place, w),
        periods={str(T): told(each(T), w) for T in CONFIG["periods"]},
    )


def model(x, y):
    middle = numpyro.sample("middle", dist.Normal(PRIOR["centre"], CONFIG["wide"]))
    slope = numpyro.sample("slope", dist.Normal(0.0, SD))
    scale = numpyro.sample("scale", dist.HalfNormal(PRIOR["spread"]))
    shape = numpyro.sample("shape", dist.Normal(0.0, PRIOR["shape"]))
    law = GeneralizedExtremeValueDistribution(middle + slope * x, scale, shape)
    numpyro.sample("y", law, obs=y)


def origins(years, y):
    """The same line with its zero in three places: how much the two numbers go together, and how hard NUTS works."""
    out, asked = {}, CONFIG["chains"]
    for name, origin in dict(CONFIG["origins"], middle=years.mean()).items():
        x = jnp.asarray(decades(years, origin))
        start = init_to_value(
            values=dict(middle=y.mean(), slope=0.0, scale=y.std(), shape=0.01)
        )
        run = MCMC(
            NUTS(model, target_accept_prob=asked["accept"], init_strategy=start),
            num_warmup=asked["warmup"],
            num_samples=asked["draws"],
            num_chains=asked["chains"],
            chain_method="vectorized",
            progress_bar=False,
        )
        run.run(
            jax.random.PRNGKey(CONFIG["seed"]),
            x,
            jnp.asarray(y),
            extra_fields=("num_steps",),
        )
        draws, extra = run.get_samples(), run.get_extra_fields()
        s = summary(run.get_samples(group_by_chain=True))
        out[name] = dict(
            origin=float(origin),
            together=float(np.corrcoef(draws["middle"], draws["slope"])[0, 1]),
            steps=float(extra["num_steps"].mean()),
            failed=float(extra["diverging"].mean()),
            worth=float(s["slope"]["n_eff"]),
            rhat=float(s["slope"]["r_hat"]),
            slope=np.quantile(draws["slope"], ENDS).tolist(),
        )
    return out


def line_given(years, sd):
    """The law of someone who has seen some of the years: the origin is in the middle of those."""
    whole = straight(years, years[0], sd)

    def law(seen):
        x = whole.place[:, 1]
        middle = jnp.where(seen, x, 0.0).sum() / seen.sum()
        return whole._replace(place=whole.place.at[:, 1].set(x - middle))

    return law


def judge(rng):
    """Records with a known slope: how often it shows, whether the range holds it, and how far off the 100-year level of the last year is, with a law that moves and one that stands still."""
    asked, out = CONFIG["judge"], []
    m, s, xi = asked["law"]
    for n in asked["lengths"]:
        years = np.arange(n, dtype=float)
        x = decades(years, years.mean())
        moving, still = (straight(years, years.mean(), sd) for sd in (SD, 0.0))

        def one(asked, moving=moving, still=still, last=x[-1]):
            v, key = asked
            draws, w = posterior(v, moving, CONFIG["draws_many"], key)
            flat, q = posterior(v, still, CONFIG["draws_many"], key)
            return (
                quantiles(draws[:, 1], w, ENDS),
                (w * (draws[:, 1] > 0)).sum(),
                quantiles(level(PERIOD, draws, last), w, ENDS),
                quantiles(level(PERIOD, flat, 0.0), q, ENDS),
                worth(w),
            )

        u = rng.uniform(size=(len(asked["slopes"]), asked["records"], n))
        shift = np.multiply.outer(asked["slopes"], x)[:, None]
        y = gev_icdf(jnp.asarray(u), m + jnp.asarray(shift), s, xi)
        y = y.reshape(-1, n)
        keys = jax.random.split(jax.random.fold_in(KEY, n), len(y))
        found = jax.lax.map(one, (y, keys), batch_size=CONFIG["batch"])
        found = [np.asarray(v).reshape(*u.shape[:2], *v.shape[1:]) for v in found]
        for slope, got, up, moves, stands, worths in zip(
            asked["slopes"], *found, strict=True
        ):
            truth = jnp.array([[m, slope, np.log(s), xi]])
            true = float(level(PERIOD, truth, x[-1])[0])
            row = dict(
                years=n,
                slope=slope,
                level=true,
                shows=float((up > asked["sure"]).mean()),
                wrong=float((up < 1 - asked["sure"]).mean()),
                inside=float(((got[:, 1] < slope) & (got[:, 2] > slope)).mean()),
                width=float(np.median(got[:, 2] - got[:, 1])),
                worth=float(worths.min()),
            )
            for name, v in dict(moves=moves, stands=stands).items():
                row[name] = dict(
                    typical=float(np.median(abs(v[:, 0] - true))),
                    middle=float(np.median(v[:, 0] - true)),
                    low=float((v[:, 2] < true).mean()),
                    high=float((v[:, 1] > true).mean()),
                )
            out.append(row)
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="There are not enough devices")
    years, y = record()
    out = dict(first=int(years[0]), maxima=y.tolist(), origin=years.mean(), sd=SD)
    out["priors"] = {}
    for name, sd in dict(CONFIG["priors"], still=0.0).items():
        said, draws, w = under(years, y, sd)
        out["priors"][name] = dict(said, sd=sd)
        print(
            name,
            {
                k: np.round(v, 3).tolist()
                for k, v in said.items()
                if k not in ("level", "hot")
            },
        )
        print("   ", *(f"{t}: {np.round(v, 1)}" for t, v in said["level"].items()))
        print("   ", *(f"{t}: {np.round(v, 4)}" for t, v in said["hot"].items()))
        if sd in (SD, 0.0):
            out["moves" if sd else "stands"] = curves(years, draws, w)
    draws, w = posterior(
        jnp.asarray(y),
        straight(years, years.mean(), CONFIG["flat"]),
        CONFIG["draws"],
        KEY,
    )
    lines = np.linspace(*CONFIG["slopes"][:2], int(CONFIG["slopes"][2]))
    bell = np.exp(-0.5 * ((lines[:, None] - draws[:, 1]) / CONFIG["blur"]) ** 2)
    out["said"] = dict(slopes=lines.tolist(), dense=(bell @ np.asarray(w)).tolist())
    out["starts"] = []
    for first in CONFIG["starts"]:
        late = years >= first
        said = under(years[late], y[late], SD)[0]
        out["starts"].append(dict(first=first, slope=said["slope"], up=said["up"]))
        print("from", first, np.round(said["slope"], 2), round(said["up"], 3))
    out["origins"] = origins(years, y)
    print(*out["origins"].items(), sep="\n")
    more, tops = later_years(CONFIG["until"])
    out["later"] = [more.tolist(), tops.tolist()]
    every, all_y = np.append(years, more), np.append(y, tops)
    out["ahead"] = {}
    for name, sd in (("moves", SD), ("stands", 0.0)):
        when, scores, worths = ahead(
            every,
            all_y,
            CONFIG["first_end"],
            line_given(every, sd),
            CONFIG["draws_many"],
            KEY,
        )
        out["ahead"][name] = scores.tolist()
        out["ahead"][f"{name}_worth"] = float(worths.min())
    out["ahead"]["years"] = when.tolist()
    gain = np.subtract(out["ahead"]["moves"], out["ahead"]["stands"])
    out["ahead"]["lead"] = float(gain.sum())
    out["ahead"]["unsure"] = float(gain.std(ddof=1) * len(gain) ** 0.5)
    print({k: v for k, v in out["ahead"].items() if np.ndim(v) == 0})
    print(dict(zip(when.astype(int).tolist(), gain.cumsum().round(2).tolist())))
    out["judge"] = judge(np.random.default_rng(CONFIG["seed"]))
    for r in out["judge"]:
        print(
            {
                k: np.round(list(v.values()), 2).tolist()
                if isinstance(v, dict)
                else round(v, 2)
                for k, v in r.items()
            }
        )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/linear_trend.json").write_text(json.dumps(out))
