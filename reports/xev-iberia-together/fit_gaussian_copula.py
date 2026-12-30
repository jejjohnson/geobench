"""The numbers of tutorial 14.2: Gaussian copulas that agree with each pair of stations at one level, and what they say above it.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_gaussian_copula
"""

import json

import jax
import numpy as np
from pyrox_xtreme.primitives import two_range_correlation
from scipy.optimize import least_squares
from scipy.stats import norm
from together import (
    HERE,
    YEARS,
    by_year,
    classes,
    distances,
    gaussian_match,
    gaussian_too,
    gumbel_match,
    gumbel_too,
    measures,
    pairs,
    range_of,
    ranks,
    redraw,
    season,
    stations,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEVELS, AT = np.array(CONFIG["levels"]), CONFIG["levels"].index(CONFIG["matched"])
jax.config.update("jax_enable_x64", True)


def curve(v, h):
    """The correlation at a distance, from the share and the two ranges."""
    share, short, long = 1 / (1 + np.exp(-v[0])), np.exp(v[1]), np.exp(v[2])
    return share * np.exp(-h / short) + (1 - share) * np.exp(-h / long)


def fitted(rho, away):
    """The two-range curve through the correlations of the pairs."""
    share, short, long = CONFIG["start"]
    start = [np.log(share / (1 - share)), np.log(short), np.log(long)]
    v = least_squares(lambda v: curve(v, away) - rho, start).x
    return dict(
        share=float(1 / (1 + np.exp(-v[0]))),
        short=float(np.exp(v[1])),
        long=float(np.exp(v[2])),
        scatter=float(np.std(curve(v, away) - rho)),
    )


def crowds(over, here):
    """How often at least so many stations pass the level at once, as if every day had all of them: (level, many)."""
    count = over.sum(1) * over.shape[1] / here[:, None]
    many = np.array(CONFIG["many"]) - 1e-9
    return (count[..., None] >= many).astype(float)


def made(corr, rng):
    """The crowds of a Gaussian copula with this correlation matrix."""
    size, turn = np.linalg.eigh(corr)
    moved = float((size < CONFIG["smallest"]).sum())
    near = turn * np.maximum(size, CONFIG["smallest"]) @ turn.T
    scale = np.sqrt(np.diag(near))
    root = np.linalg.cholesky(near / scale / scale[:, None])
    out, days = 0, CONFIG["days"]
    for first in range(0, days, CONFIG["batch"]):
        step = min(CONFIG["batch"], days - first)
        z = rng.standard_normal((step, len(corr))) @ root.T
        over = z[:, :, None] > norm.ppf(LEVELS)
        out = out + crowds(over, np.full(step, len(corr))).sum(0)
    return out / days, moved


def tell(rng):
    """How often a record picks the copula that made it, when it has to choose between a Gaussian and a Gumbel copula that agree at one level."""
    c = CONFIG["tell"]
    q = 1 - (1 - CONFIG["matched"]) * np.geomspace(1, 1e-5, c["steps"])
    too = gaussian_too(CONFIG["matched"], c["correlation"])
    theta = gumbel_match(CONFIG["matched"], too)
    # the smaller of two uniform values, given that both pass the level
    tails = [
        (1 - q) * f(q, v) / ((1 - q[0]) * too)
        for f, v in ((gaussian_too, c["correlation"]), (gumbel_too, theta))
    ]
    mass = np.array([np.append(-np.diff(t), t[-1]) for t in tails])
    gain = np.log(mass[0] / mass[1])
    rows = []
    for years in c["years"]:
        both = rng.binomial(int(years * c["days"]), (1 - q[0]) * too, (2, c["repeats"]))
        right = []
        for k, sign in ((0, 1), (1, -1)):
            total = np.array(
                [gain[rng.choice(len(gain), n, p=mass[k])].sum() for n in both[k]]
            )
            right.append(float((sign * total > 0).mean()))
        rows.append(dict(years=years, right=float(np.mean(right))))
    return rows


if __name__ == "__main__":
    where = stations()
    i, j, away = pairs(where)
    near, weights = classes(away), redraw(CONFIG["seed"])
    rng = np.random.default_rng(CONFIG["seed"])
    toy = np.array(CONFIG["toy"]["levels"])
    out = dict(levels=LEVELS.tolist(), away=np.round(away, 1).tolist())
    rho = CONFIG["toy"]["correlation"]
    theta = 1 / (1 - 2 / np.pi * np.arcsin(rho))  # the same Kendall's tau
    out["toy"] = dict(
        levels=toy.tolist(),
        gaussian=gaussian_too(toy, rho).tolist(),
        gumbel=gumbel_too(toy, 2 ** (1 / theta)).tolist(),
    )
    for kind in ("heat", "rain"):
        year, x = season(kind)
        u = ranks(x)
        n, over = by_year(year, u, LEVELS, i, j)

        def by_class(n, over):
            too = measures(n.astype(float), over.astype(float))[0]
            rho = gaussian_match(CONFIG["matched"], too[:, AT])
            theta = gumbel_match(CONFIG["matched"], too[:, AT])
            says = np.stack([gaussian_too(q, rho) for q in LEVELS], 1)
            other = np.stack([gumbel_too(q, theta) for q in LEVELS], 1)
            return rho, np.array(
                [[m[c].mean(0) for c in near] for m in (too, says, other)]
            )

        rho, middle = by_class(n.sum(0), over.sum(0))
        draws = np.array(
            [
                by_class(np.tensordot(w, n, 1), np.tensordot(w, over, 1))[1]
                for w in weights
            ]
        )
        ratio, ratios = middle[0] / middle[1], draws[:, 0] / draws[:, 1]
        fit = fitted(rho, away)
        # --- stations at once ---
        here = np.isfinite(u).sum(1)
        full = here >= CONFIG["present"]
        passed = np.where(np.isfinite(u), u, 0)[full][:, :, None] > LEVELS
        each = crowds(passed, here[full])
        t = np.array([each[year[full] == y].sum(0) for y in YEARS])
        size = np.array([(year[full] == y).sum() for y in YEARS])
        again = np.array([np.tensordot(w, t, 1) / (w @ size) for w in weights])
        corr = np.eye(len(where))
        corr[i, j] = corr[j, i] = rho
        by_pair, moved = made(corr, rng)
        smooth = two_range_correlation(
            distances(where), fit["share"], fit["short"], fit["long"]
        )
        by_curve, _ = made(np.asarray(smooth), rng)
        out[kind] = dict(
            rho=np.round(rho, 3).tolist(),
            curve=fit,
            seen=middle[0].tolist(),
            range=range_of(draws[:, 0]).tolist(),
            gaussian=middle[1].tolist(),
            gumbel=middle[2].tolist(),
            ratio=ratio.tolist(),
            ratio_range=range_of(ratios).tolist(),
            crowds=dict(
                days=int(full.sum()),
                seen=each.mean(0).tolist(),
                range=range_of(again).tolist(),
                pairs=by_pair.tolist(),
                curve=by_curve.tolist(),
                moved=moved,
            ),
        )
        print(kind, fit, "eigenvalues lifted", moved)
        for m in range(len(near)):
            print(
                near[m].sum(),
                *(np.round(q[m], 3) for q in middle),
                "ratio",
                np.round(ratio[m][-3:], 2),
                np.round(out[kind]["ratio_range"][m][-3:], 2).tolist(),
            )
        for k, q in enumerate(LEVELS):
            if q in CONFIG["counted"]:
                print(
                    q,
                    np.round(each.mean(0)[k], 5),
                    np.round(range_of(again)[k], 5).tolist(),
                    np.round(by_pair[k], 5),
                    np.round(by_curve[k], 5),
                )
    out["tell"] = tell(rng)
    print(out["toy"], out["tell"])
    (HERE / "fits/gaussian_copula.json").write_text(json.dumps(out))
