"""Tutorial 6.4: L-moments. What one year does to them and to ordinary moments, the GEV that shares them, where records lie on the diagram of two ratios, and how the fit does against the likelihood and a posterior on short records. Writes `fits/l_moments.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from fit_shape_prior import CONFIG as PRIORS, answer, far_away, on_shapes, prior_of
from laws import CONFIG as SHARED, ENDS, HERE as LAWS, seville
from pyrox_xtreme.primitives import (
    gev_fit_l_moments,
    gev_icdf,
    gev_return_level,
    sample_l_moments,
)
from scipy.stats import skew
from shared import HERE, climb_all

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PERIOD = float(SHARED["period"])
moments_all = jax.jit(jax.vmap(sample_l_moments))
fit_all = jax.jit(jax.vmap(gev_fit_l_moments))


def by_l_moments(y):
    return np.stack([np.asarray(q) for q in fit_all(jnp.asarray(y))], 1)


def by_likelihood(y):
    """The most likely law, and nan where the likelihood has no top."""
    v, _, top = (np.asarray(q) for q in climb_all(jnp.asarray(y)))
    return np.where(
        top[:, None], np.stack([v[:, 0], np.exp(v[:, 1]), v[:, 2]], 1), np.nan
    )


def level(law):
    return np.asarray(gev_return_level(PERIOD, *jnp.asarray(law).T))


def forbids(y, law):
    """Whether a law has its ceiling below the hottest year of its own record."""
    m, s, xi = law.T
    return (xi < 0) & (m - s / np.where(xi < 0, xi, -1.0) <= y.max(1))


def dragged(y):
    """What the fit says when the hottest year of the record is somewhere else."""
    low, high, many = CONFIG["drag"]
    at = np.linspace(low, high, int(many))
    records = np.tile(y, (len(at), 1))
    records[:, y.argmax()] = at
    m, l2, t3, _ = (np.asarray(q) for q in moments_all(jnp.asarray(records)))
    ours, likely = by_l_moments(records), by_likelihood(records)
    return dict(
        at=at.tolist(),
        sd=records.std(1, ddof=1).tolist(),
        skew=skew(records, axis=1).tolist(),
        l2=l2.tolist(),
        t3=t3.tolist(),
        shape=ours[:, 2].tolist(),
        level=level(ours).tolist(),
        likely_shape=likely[:, 2].tolist(),
        likely_level=level(likely).tolist(),
    )


def ratios_of(shapes):
    """L-skewness and L-kurtosis of a GEV, from their integrals over the quantiles."""
    x, w = np.polynomial.legendre.leggauss(CONFIG["nodes"])
    v = 0.5 * (x + 1)
    u = v**2 * (3 - 2 * v)  # crowds the nodes at both ends
    w = 0.5 * w * 6 * v * (1 - v)
    q = np.asarray(
        gev_icdf(jnp.asarray(u)[None], 0.0, 1.0, jnp.asarray(shapes)[:, None])
    )
    second, third, fourth = (
        (q * w * p).sum(1)
        for p in (2 * u - 1, 6 * u**2 - 6 * u + 1, 20 * u**3 - 30 * u**2 + 12 * u - 1)
    )
    return third / second, fourth / second


def ratios(y):
    _, _, t3, t4 = (np.asarray(q) for q in moments_all(jnp.asarray(y)))
    return np.stack([t3, t4], 1)


def diagram(y, rng):
    low, high, many = CONFIG["line"]
    shapes = np.linspace(low, high, int(many))
    rain = np.array(json.loads((LAWS / "fits/frechet.json").read_text())["maxima"])
    cloud = CONFIG["cloud"]
    made = lambda n: gev_icdf(
        jnp.asarray(rng.uniform(size=(cloud["records"], n))),
        *CONFIG["typical"],
        CONFIG["laws"]["heat"],
    )
    return dict(
        shapes=shapes.tolist(),
        line=np.stack(ratios_of(shapes), 1).tolist(),
        seville=ratios(y[None])[0].tolist(),
        valencia=ratios(rain[None])[0].tolist(),
        iberia=ratios(far_away().T).tolist(),
        cloud={n: ratios(np.asarray(made(n))).tolist() for n in cloud["years"]},
        rain=by_l_moments(rain[None])[0].tolist(),
    )


def resampled(laws, n, rng):
    """The range of the level when records from each fitted law are fitted again."""
    u = rng.uniform(size=(len(laws), CONFIG["again"], n))
    y = gev_icdf(
        jnp.asarray(u), *(jnp.asarray(laws[:, k])[:, None, None] for k in range(3))
    )
    again = level(by_l_moments(np.asarray(y).reshape(-1, n))).reshape(u.shape[:2])
    return np.quantile(again, ENDS, axis=1).T


def scores(found, true, records):
    ok = np.isfinite(found)
    off = np.where(ok, found, np.inf) - true
    return dict(
        typical=float(np.median(abs(off))),
        worst=float(np.quantile(abs(off), 0.9)),
        bias=float(np.median(off)),
        none=float(1 - ok.mean()),
        records=records,
    )


def judge(rng):
    """Three ways to fit, on made-up records with a known 100-year level."""
    prior, out = on_shapes(prior_of(PRIORS["priors"]["series"]))[None], {}
    for name, xi in CONFIG["laws"].items():
        law = (*CONFIG["typical"], xi)
        true, rows = float(level(np.array([law]))[0]), []
        for n in CONFIG["years"]:
            y = np.asarray(
                gev_icdf(jnp.asarray(rng.uniform(size=(CONFIG["records"], n))), *law)
            )
            few = y[: CONFIG["slow"]]
            ours, likely = by_l_moments(y), by_likelihood(y)
            _, believed, _ = answer(jnp.asarray(few), prior, SHARED["prior"]["centre"])
            ends = resampled(ours[: len(few)], n, rng)
            rows.append(
                dict(
                    years=n,
                    l_moments=scores(level(ours), true, len(y)),
                    likelihood=scores(level(likely), true, len(y)),
                    posterior=scores(believed[:, 0, 0], true, len(few)),
                    forbids=float(forbids(y, ours).mean()),
                    inside=float(((ends[:, 1] <= true) & (true <= ends[:, 2])).mean()),
                    low=float((ends[:, 2] < true).mean()),
                    shape_spread={
                        k: float(np.nanstd(v[:, 2]))
                        for k, v in dict(l_moments=ours, likelihood=likely).items()
                    },
                    shape_bias={
                        k: float(np.nanmean(v[:, 2]) - xi)
                        for k, v in dict(l_moments=ours, likelihood=likely).items()
                    },
                )
            )
        out[name] = dict(level=true, rows=rows)
    return out


if __name__ == "__main__":
    rng, record = np.random.default_rng(CONFIG["seed"]), seville()
    y = record.to_numpy()
    out = dict(first=int(record.index[0].year), maxima=y.tolist())
    out["moments"] = [float(q) for q in sample_l_moments(jnp.asarray(y))]
    out["seville"] = []
    for n in CONFIG["years"]:
        ours, likely = by_l_moments(y[None, -n:]), by_likelihood(y[None, -n:])
        ends = resampled(ours, n, rng)[0]
        out["seville"].append(
            dict(
                years=n,
                l_moments=ours[0].tolist(),
                likelihood=likely[0].tolist(),
                level=float(level(ours)[0]),
                ends=ends[1:].tolist(),
                likely=float(level(likely)[0]),
                ceiling=float(ours[0, 0] - ours[0, 1] / ours[0, 2]),
                hottest=float(y[-n:].max()),
            )
        )
        print(out["seville"][-1])
    out["drag"] = dragged(y)
    for i in (0, 5, 10, 20, 32):
        print({k: round(v[i], 3) for k, v in out["drag"].items()})
    out["diagram"] = diagram(y, rng)
    print({k: np.round(out["diagram"][k], 3) for k in ("seville", "valencia", "rain")})
    out["judge"] = judge(rng)
    for k, v in out["judge"].items():
        for r in v["rows"]:
            print(
                k,
                r["years"],
                {
                    a: [round(r[a][q], 2) for q in ("typical", "worst", "bias", "none")]
                    for a in ("l_moments", "likelihood", "posterior")
                },
                "forbids",
                round(r["forbids"], 3),
                "inside",
                round(r["inside"], 2),
                "low",
                round(r["low"], 2),
                r["shape_spread"],
            )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/l_moments.json").write_text(
        json.dumps(out).replace("NaN", "null").replace("Infinity", "null")
    )
