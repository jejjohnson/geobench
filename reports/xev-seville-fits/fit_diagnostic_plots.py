"""Tutorial 6.3: how to see that a fit is wrong. The plots of Seville and of six bad fits, bands for them that know the law was fitted, and how often four tests find each problem. Writes `fits/diagnostic_plots.json`."""

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
from laws import SEVILLE, seville
from pyrox_xtreme.primitives import gev_cdf, gev_icdf, gev_log_prob
from scipy.stats import beta, chi2, norm
from shared import CONFIG as SEARCH, HERE, climb_all

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LAW = CONFIG["law"]
SHARE = CONFIG["inside"]
LOWEST = SEARCH["lowest_shape"] + 1e-3


def fit_gev(y):
    v = np.asarray(climb_all(jnp.asarray(y))[0])
    return np.stack([v[:, 0], np.exp(v[:, 1]), v[:, 2]], 1)


def fit_gumbel(y):
    """The most likely Gumbel of each record: its scale solves one equation, and the location follows."""
    spread, mean = y.std(1), y.mean(1)
    low, high = (q * spread for q in CONFIG["gumbel_scales"])
    lean = lambda s: np.exp(-(y - y.min(1, keepdims=True)) / s[:, None])
    for _ in range(CONFIG["gumbel_steps"]):
        s = 0.5 * (low + high)
        w = lean(s)
        more = mean - (w * y).sum(1) / w.sum(1) > s
        low, high = np.where(more, s, low), np.where(more, high, s)
    return np.stack([y.min(1) - s * np.log(lean(s).mean(1)), s, 0 * s], 1)


def fit_normal(y):
    return np.stack([y.mean(1), y.std(1)], 1)


def below(y, law):
    """The chance that the fitted law gives to less than each value."""
    if law.shape[-1] == 2:
        return norm.cdf(y, law[..., :1], law[..., 1:])
    return np.asarray(
        gev_cdf(jnp.asarray(y), *(jnp.asarray(law[..., [k]]) for k in range(3)))
    )


def value(u, law):
    if len(law) == 2:
        return norm.ppf(u, *law)
    return np.asarray(gev_icdf(jnp.asarray(u), *law))


def tests(y, law):
    """Four numbers that grow when something is wrong: the largest gap between the two sides of a PP plot, the same with more weight on the ends, how odd the hottest year is, and how much the years lean over time."""
    n = y.shape[1]
    u = np.clip(below(y, law), 1e-12, 1 - 1e-12)
    s, i = np.sort(u, 1), np.arange(1, n + 1)
    ks = np.maximum(i / n - s, s - (i - 1) / n).max(1)
    ad = -n - ((2 * i - 1) * (np.log(s) + np.log1p(-s[:, ::-1]))).mean(1)
    top = abs(norm.ppf(np.clip(beta.cdf(s[:, -1], n, 1), 1e-12, 1 - 1e-12)))
    t = i - i.mean()
    ranks = y.argsort(1).argsort(1) - (n - 1) / 2
    lean = abs((ranks * t).sum(1) / np.sqrt((ranks**2).sum(1) * (t**2).sum()))
    return dict(gap=ks, ends=ad, top=top, lean=lean)


def ordinary(n, fit, rng, law=LAW):
    """Records from a law of the family that's fitted, and their sorted chances after the fit."""
    y = value(rng.uniform(size=(CONFIG["records"], n)), law)
    laws = fit(y)
    return y, laws, np.sort(below(y, laws), 1)


def band(u, inside):
    """The band that this share of the records doesn't leave at any rank, and the share of records that leave the band of each rank alone."""
    n = u.shape[1]
    ranks = u.argsort(0).argsort(0)
    edge = np.minimum(ranks, len(u) - 1 - ranks).min(
        1
    )  # how far a record goes to the edge
    cut = int(np.quantile(edge, 1 - inside))
    s = np.sort(u, 0)
    each = int((1 - inside) / 2 * len(u))
    return dict(
        low=s[cut],
        high=s[-1 - cut],
        each_low=s[each],
        each_high=s[-1 - each],
        leaves=float((edge < each).mean()),
        n=n,
    )


def problems(y, rng):
    """What can go wrong with records from the law, and the family that is fitted in spite of it."""
    records, n = y.shape
    line = np.linspace(-0.5, 0.5, n) * CONFIG["trend"]
    other = rng.uniform(size=y.shape) < CONFIG["other"]["share"]
    typo = y.copy()
    typo[np.arange(records), rng.integers(n, size=records)] += CONFIG["typo"]
    return dict(
        nothing=(y, fit_gev),
        gumbel=(y, fit_gumbel),
        normal=(y, fit_normal),
        other=(y + CONFIG["other"]["warmer"] * other, fit_gev),
        typo=(typo, fit_gev),
        stuck=(np.minimum(y, CONFIG["stuck"]), fit_gev),
        trend=(y + line, fit_gev),
    )


def power(rng):
    """How often each test finds each problem, when it's allowed to cry wolf in 5 % of the records."""
    out, bands, textbook = {}, {}, {}
    for n in CONFIG["lengths"]:
        cuts = {}
        for name, fit, law in (
            ("gev", fit_gev, LAW),
            ("gumbel", fit_gumbel, [*LAW[:2], 0.0]),
            ("normal", fit_normal, LAW[:2]),
        ):
            y, laws, u = ordinary(n, fit, rng, law)
            cuts[name] = {
                k: np.quantile(v, 1 - CONFIG["alarm"])
                for k, v in tests(y, laws).items()
            }
            bands[name, n] = band(u, SHARE)
            if name == "gev":
                textbook[n] = float(
                    (tests(y, laws)["gap"] > CONFIG["kolmogorov"] / np.sqrt(n)).mean()
                )
        y = value(rng.uniform(size=(CONFIG["records"], n)), LAW)
        rows = {}
        for name, (z, fit) in problems(y, rng).items():
            cut, laws = cuts[name if name in cuts else "gev"], fit(z)
            rows[name] = {
                k: float((v > cut[k]).mean()) for k, v in tests(z, laws).items()
            }
            # records whose likelihood only stops at the lowest shape that the search allows
            rows[name]["no_top"] = float((laws[:, -1] < LOWEST).mean())
        out[n] = rows
    return out, bands, textbook


def chart(y, fit, edges, start, step=1.0):
    """Everything that the plots of one record need."""
    law = fit(y[None])[0]
    n, order = len(y), np.argsort(y)
    p = np.arange(1, n + 1) / (n + 1)
    years = np.geomspace(*CONFIG["curve"][:2], int(CONFIG["curve"][2]))
    return dict(
        law=law.tolist(),
        y=y[order].tolist(),
        when=(start + order * step).tolist(),
        p=p.tolist(),
        u=below(y[None], law[None])[0][order].tolist(),
        model=value(p, law).tolist(),
        low=value(edges["low"], law).tolist(),
        high=value(edges["high"], law).tolist(),
        ulow=edges["low"].tolist(),
        uhigh=edges["high"].tolist(),
        curve=value(1 - 1 / years, law).tolist(),
    )


def halves():
    """The highest temperature of each warm and of each cool half year in Seville, as if they were one record."""
    days = pd.read_csv(
        SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True
    ).highest
    first, last = CONFIG["halves"]
    warm = (days.index.month >= first) & (days.index.month <= last)
    table = days.groupby([days.index.year, ~warm]).max().unstack()
    return table.loc[: seville().index[-1].year].to_numpy().ravel()


def p_values(y, fit, rng):
    """The share of made-up records from the fitted law that look at least as odd."""
    law = fit(y[None])
    made = value(rng.uniform(size=(CONFIG["records"], len(y))), law[0])
    seen, usual = tests(y[None], law), tests(made, fit(made))
    return {k: float((usual[k] >= seen[k][0]).mean()) for k in seen}


def ratio(y):
    """Twice the log likelihood that the free shape gains over a Gumbel, and the chance of so much by luck."""
    best = [
        float(gev_log_prob(jnp.asarray(y), *fit(y[None])[0]).sum())
        for fit in (fit_gumbel, fit_gev)
    ]
    gain = 2 * (best[1] - best[0])
    return dict(gain=gain, chance=float(chi2.sf(gain, 1)))


if __name__ == "__main__":
    rng, record = np.random.default_rng(CONFIG["seed"]), seville()
    y, first = record.to_numpy(), int(record.index[0].year)
    n = len(y)
    out = dict(first=first, maxima=y.tolist())
    out["power"], bands, out["textbook"] = power(rng)
    print("records that the limit of the textbooks calls wrong", out["textbook"])
    for k, v in out["power"].items():
        print(
            k,
            *[f"{a}: { {q: round(w, 2) for q, w in r.items()} }" for a, r in v.items()],
            sep="\n   ",
        )
    out["leaves"] = {f"{a} {b}": v["leaves"] for (a, b), v in bands.items()}
    print("records that leave the band of single ranks", out["leaves"])
    two = halves()
    typo = y.copy()
    typo[y.argmax()] = CONFIG["swapped"]
    line = np.linspace(-0.5, 0.5, n) * CONFIG["trend"]
    cases = dict(
        nothing=(y, fit_gev, 1.0),
        gumbel=(y, fit_gumbel, 1.0),
        normal=(y, fit_normal, 1.0),
        halves=(two, fit_gev, 0.5),
        typo=(typo, fit_gev, 1.0),
        stuck=(np.minimum(y, CONFIG["stuck"]), fit_gev, 1.0),
        trend=(y + line, fit_gev, 1.0),
    )
    out["cases"], edges = {}, {}
    for k, (v, fit, step) in cases.items():  # each band from the law of its own fit
        u = ordinary(len(v), fit, rng, fit(v[None])[0])[2]
        edges[k] = band(u, SHARE)
        out["cases"][k] = chart(v, fit, edges[k], first, step)
    out["gumbel_or_gev"] = ratio(y)
    print("Gumbel against GEV", out["gumbel_or_gev"])
    out["odd"] = {k: p_values(v, fit, rng) for k, (v, fit, _) in cases.items()}
    for k, v in out["cases"].items():
        outside = sum(a < b or a > c for a, b, c in zip(v["y"], v["low"], v["high"]))
        print(
            k,
            np.round(v["law"], 2),
            "outside",
            outside,
            {a: round(b, 3) for a, b in out["odd"][k].items()},
            "100-year level",
            round(float(value(0.99, v["law"])), 1),
        )
    law = out["cases"]["nothing"]["law"]
    made = value(rng.uniform(size=(CONFIG["lineup"], n)), law)
    out["lineup"] = [chart(v, fit_gev, edges["nothing"], first) for v in made]
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/diagnostic_plots.json").write_text(json.dumps(out))
