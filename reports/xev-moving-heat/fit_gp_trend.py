"""Tutorial 8.3: the location of Seville's yearly maxima is a Gaussian process in time. What a lengthscale claims, whether the record knows it, what the curve does in a gap and after the last year, with a flat mean and around a line. Writes `fits/gp_trend.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from curves import Bumps, half_normal, lines, shaped, spline
from laws import CONFIG as LAWS, ENDS
from moving import HERE, ahead, numbers_of, posterior, quantiles, told, worth
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob
from trends import NOTHING, PRIOR, decades, later_years, record, straight

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LINE, BENT = (
    read_settings(HERE / f"{name}.py") for name in ("fit_linear_trend", "fit_splines")
)
KEY, SD = jax.random.key(CONFIG["seed"]), LINE["slope_sd"]
PERIOD = float(LAWS["period"])
LENGTHS, SIZES = (
    np.geomspace(*CONFIG[k][:2], int(CONFIG[k][2])) for k in ("lengths", "sizes")
)


def matern(gap, length, smooth):
    """The correlation of two years, for a Matérn kernel that's once (1.5) or twice (2.5) smooth."""
    r = np.sqrt(2 * smooth) * abs(gap) / length
    return (1 + r + (r**2 / 3 if smooth == 2.5 else 0)) * np.exp(-r)


def waves(years, length, smooth, many):
    """The strongest directions of the kernel: K ≈ F Fᵀ, (year, wave)."""
    size, turn = np.linalg.eigh(matern(years[:, None] - years, length, smooth))
    return (turn * np.sqrt(np.maximum(size, 0)))[:, ::-1][:, :many]


def process(years, middle, slope_sd, lengths, sizes, many, smooth=None):
    """μₜ = μ₀ + β xₜ + a f(t), with f a GP of variance one, for each pair of a lengthscale and a size a."""
    smooth = smooth or CONFIG["smooth"]["page"]
    ell, a = (v.ravel() for v in np.meshgrid(lengths, sizes, indexing="ij"))
    each = {v: waves(years, v, smooth, many) for v in lengths}
    n = len(years)
    rest = np.c_[np.ones(n), decades(years, middle), np.zeros((n, 2))]
    place = np.stack([np.c_[s * each[v], rest] for v, s in zip(ell, a, strict=True)])
    tight = [
        PRIOR["reach"] ** -2,
        (slope_sd or NOTHING) ** -2,
        1e-8,
        PRIOR["shape"] ** -2,
    ]
    precision = np.diag(np.r_[np.ones(many), tight])
    centre, spread = CONFIG["length_prior"]
    belief = -0.5 * (np.log(ell / centre) / spread) ** 2
    belief = belief + half_normal(a, CONFIG["size_reach"])
    law = shaped(place, np.broadcast_to(precision, (len(a), *precision.shape)), belief)
    return law._replace(centre=jnp.zeros(many + 4).at[many].set(PRIOR["centre"]))


def places(law, draws):
    """The location of every year for each draw: (hyper · draw, year)."""
    each = draws.reshape(len(law.belief), -1, draws.shape[-1])
    n = law.place.shape[-2]
    return jnp.einsum("hnp,hdp->hdn", law.place, each).reshape(-1, n)


def curve(span, y, seen, middle, slope_sd, **more):
    """The curve over a span of years of which some are seen, with every lengthscale and size weighed."""
    lengths, sizes = more.pop("lengths", LENGTHS), more.pop("sizes", SIZES)
    law = process(span, middle, slope_sd, lengths, sizes, CONFIG["waves"], **more)
    draws, w = posterior(y, law, CONFIG["draws"], KEY, seen)
    share = np.asarray(w).reshape(len(lengths), len(sizes), -1).sum(-1)
    at = lambda values, p: np.interp(ENDS, np.cumsum(p) - p / 2, values).tolist()
    return dict(
        worth=float(worth(w)),
        shares=share.tolist(),
        length=at(lengths, share.sum(1)),
        size=at(sizes, share.sum(0)),
        slope=told(draws[:, -3], w),
        scale=told(jnp.exp(draws[:, -2]), w),
        shape=told(draws[:, -1], w),
        **lines(places(law, draws), draws, w, PERIOD),
    )


def explained(years, y, middle):
    """log p(record | lengthscale), up to a constant, with the sizes averaged: the weights without the prior on the lengthscale."""
    law = process(years, middle, 0.0, LENGTHS, SIZES, CONFIG["waves"])
    law = law._replace(
        belief=jnp.tile(half_normal(SIZES, CONFIG["size_reach"]), len(LENGTHS))
    )
    w = posterior(y, law, CONFIG["draws"], KEY)[1]
    return np.log(np.asarray(w).reshape(len(LENGTHS), -1).sum(1)).tolist()


def rivals(years):
    """The laws of this chapter on the same years, small enough for many fits."""
    every, middle = CONFIG["every"], years.mean()
    small = (LENGTHS[::every], SIZES[::every], CONFIG["waves_many"])
    bumps = Bumps(years[0], years[-1], BENT["spacing"])
    taus = np.geomspace(*BENT["taus"][:2], int(BENT["taus"][2]))[::every]
    return dict(
        still=straight(years, middle, 0.0),
        line=straight(years, middle, SD),
        spline=spline(years, bumps, 2, taus, BENT["reach"][2], SD),
        gp=process(years, middle, 0.0, *small),
        both=process(years, middle, SD, *small),
    )


def gaps(years, y, law):
    """Hide ten years in a row, everywhere in the record, and score them together: log p(hidden | the others), nats."""
    n, size = len(years), CONFIG["block"]
    starts = np.arange(0, n - size + 1, size)
    y = jnp.asarray(y)

    def one(asked):
        begin, key = asked
        at = begin + jnp.arange(size)
        seen = jnp.ones(n, bool).at[at].set(False)
        draws, w = posterior(y, law, CONFIG["draws_many"], key, seen)
        each = jax.vmap(lambda t: gev_log_prob(y[t], *numbers_of(law, draws, t)))(at)
        return jnp.log((w * jnp.exp(each.sum(0))).sum()), worth(w)

    keys = jax.random.split(KEY, len(starts))
    scores, worths = jax.lax.map(one, (jnp.asarray(starts), keys))
    return dict(
        starts=years[starts].tolist(),
        scores=np.asarray(scores).tolist(),
        worth=float(worths.min()),
    )


def judge(n, rng):
    """Records that rise along a line, and the location some years after their end, with a flat mean and around a line."""
    asked = CONFIG["judge"]
    m, s, xi = asked["law"]
    after = np.array(asked["after"])
    span = np.r_[np.arange(n), n - 1 + after[1:]].astype(float)
    middle = (n - 1) / 2
    true = m + asked["slope"] * decades(span, middle)
    u = rng.uniform(size=(asked["records"], n))
    y = gev_icdf(jnp.asarray(u), jnp.asarray(true[:n]), s, xi)
    y = jnp.concatenate([y, jnp.zeros((len(y), len(after) - 1))], 1)
    seen, last = jnp.arange(len(span)) < n, np.r_[n - 1, n : len(span)]
    every = CONFIG["every"]
    grids = LENGTHS[::every], SIZES[::every], CONFIG["waves_many"]
    out = dict(after=after.tolist(), true=true[last].tolist())
    for name, sd in dict(gp=0.0, both=SD).items():
        law = process(span, middle, sd, *grids)

        def one(asked, law=law):
            v, key = asked
            draws, w = posterior(v, law, CONFIG["draws_many"], key, seen)
            return quantiles(places(law, draws)[:, last], w, ENDS)

        keys = jax.random.split(KEY, len(y))
        got = np.asarray(jax.lax.map(one, (y, keys), batch_size=4))
        off = got[:, 0] - true[last]
        out[name] = dict(
            middle=np.median(off, 0).tolist(),
            typical=np.median(abs(off), 0).tolist(),
            inside=((got[:, 1] < true[last]) & (got[:, 2] > true[last]))
            .mean(0)
            .tolist(),
        )
    return out


if __name__ == "__main__":
    years, y = record()
    middle, n = years.mean(), len(years)
    span = np.arange(years[0], CONFIG["until"] + 1)
    full = jnp.asarray(np.r_[y, np.zeros(len(span) - n)])
    seen = jnp.arange(len(span)) < n
    out = dict(lengths=LENGTHS.tolist(), sizes=SIZES.tolist(), years=span.tolist())

    z = np.random.default_rng(CONFIG["seed"]).normal(
        size=(CONFIG["waves"], CONFIG["shown"])
    )
    page = CONFIG["smooth"]["page"]
    out["prior"] = [
        (CONFIG["size"] * waves(years, v, page, CONFIG["waves"]) @ z).T.tolist()
        for v in CONFIG["dial"]
    ]
    kept = [(waves(span, v, page, CONFIG["waves"]) ** 2).sum(1).min() for v in LENGTHS]
    print("variance kept, at least", np.round(kept, 3))
    out["dial"] = [
        dict(curve(span, full, seen, middle, 0.0, lengths=np.array([v])), length=v)
        for v in CONFIG["dial"]
    ]
    out["explained"] = explained(years, jnp.asarray(y), middle)
    print("explained", np.round(out["explained"], 2))
    out["curves"] = dict(
        gp=curve(span, full, seen, middle, 0.0),
        both=curve(span, full, seen, middle, SD),
        rough=curve(span, full, seen, middle, 0.0, smooth=CONFIG["smooth"]["rough"]),
    )
    a, b = CONFIG["hidden"]
    gap = seen & ~((span >= a) & (span <= b))
    out["gap"] = {
        k: curve(span, full, gap, middle, sd) for k, sd in dict(gp=0.0, both=SD).items()
    }
    at = [0, 24, 36, 50, 71, 81, 99, 121]
    for k, r in [*out["curves"].items(), *out["gap"].items()]:
        print(k, "worth", int(r["worth"]))
        for q in ("length", "size", "slope", "scale", "shape"):
            print("  ", q, np.round(r[q], 2), end="")
        print("\n  ", np.round(np.array(r["location"])[at], 1).tolist())
        print("  ", np.round(np.array(r["level"])[at], 1).tolist())
    more, tops = later_years(LINE["until"])
    every, all_y = np.append(years, more), np.append(y, tops)
    laws = rivals(every)
    out["ahead"] = {}
    for name in ("gp", "both"):
        when, scores, worths = ahead(
            every,
            all_y,
            LINE["first_end"],
            lambda _, law=laws[name]: law,
            CONFIG["draws_many"],
            KEY,
        )
        out["ahead"][name] = scores.tolist()
        out["ahead"][f"{name}_worth"] = float(worths.min())
        print("ahead", name, round(scores.sum(), 2), worths.min())
    out["ahead"]["years"] = when.tolist()
    out["gaps"] = {k: gaps(every, all_y, law) for k, law in laws.items()}
    for k, r in out["gaps"].items():
        print(
            "gaps", k, round(sum(r["scores"]), 2), np.round(r["scores"], 1), r["worth"]
        )
    out["judge"] = judge(n, np.random.default_rng(CONFIG["seed"]))
    print(out["judge"])
    (HERE / "fits/gp_trend.json").write_text(json.dumps(out))
