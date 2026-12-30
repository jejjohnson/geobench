"""Tutorial 8.2: the location of Seville's yearly maxima follows a P-spline. How rough the curve may be, how many bumps it needs (it doesn't matter), what the order of the penalty says about the future, and how it does on made-up records and on the next year. Writes `fits/splines.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from curves import Bumps, lines, spline, truths
from laws import CONFIG as LAWS, ENDS
from moving import (
    HERE,
    ahead,
    climb,
    log_posterior,
    posterior,
    quantiles,
    told,
    worth,
)
from pyrox_xtreme.primitives import gev_icdf, gev_return_level
from trends import later_years, record, straight

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LINE = read_settings(HERE / "fit_linear_trend.py")
PERIOD, SD = float(LAWS["period"]), LINE["slope_sd"]
KEY = jax.random.key(CONFIG["seed"])
TAUS = np.geomspace(*CONFIG["taus"][:2], int(CONFIG["taus"][2]))


def law_of(years, bumps, order=2, taus=TAUS):
    return spline(years, bumps, order, taus, CONFIG["reach"][order], SD)


def freedom(v, y, law, precision):
    """How many free numbers the curve uses: the trace of (H + P)⁻¹ H, with H the curvature of the likelihood and P that of the prior."""
    whole = -jax.hessian(lambda u: log_posterior(u, y, law, precision))(v)
    p = len(v) - 2
    return p - jnp.trace(jnp.linalg.solve(whole, precision)[:p, :p])


def dial(years, y, bumps):
    """The curve for one roughness at a time."""
    law, out = law_of(years, bumps, taus=np.array(CONFIG["dial"])), []
    at = jnp.asarray(bumps(years))
    for i, tau in enumerate(CONFIG["dial"]):
        one = law._replace(
            precision=law.precision[i : i + 1], belief=law.belief[i : i + 1]
        )
        draws, w = posterior(y, one, CONFIG["draws"], KEY)
        top = climb(y, one, one.precision[0])[0]
        out.append(
            dict(
                tau=tau,
                free=float(freedom(top, y, one, one.precision[0])),
                **lines(draws[:, :-2] @ at.T, draws, w, PERIOD),
            )
        )
    return out


def curve(years, y, order, spacing):
    """The curve with every roughness weighed, on to the last year that is asked for."""
    bumps = Bumps(years[0], years[-1], spacing, CONFIG["until"])
    draws, w = posterior(y, law_of(years, bumps, order), CONFIG["draws"], KEY)
    span = np.arange(years[0], CONFIG["until"] + 1)
    share = np.asarray(w).reshape(len(TAUS), -1).sum(1)
    away = draws[:, :-2] @ jnp.asarray(bumps(CONFIG["compared"])).T
    return dict(
        spacing=spacing,
        bumps=Bumps(years[0], years[-1], spacing).many,
        worth=float(worth(w)),
        tau=np.interp(ENDS, np.cumsum(share) - share / 2, TAUS).tolist(),
        taus=share.tolist(),
        years=span.tolist(),
        warmed=told(away[:, 1] - away[:, 0], w),
        changes=told(
            jnp.diff(away, axis=1) * 10 / jnp.diff(jnp.array(CONFIG["compared"])), w
        ),
        faster=float((w * (away[:, 2] - away[:, 1] > away[:, 1] - away[:, 0])).sum()),
        scale=told(jnp.exp(draws[:, -2]), w),
        shape=told(draws[:, -1], w),
        **lines(draws[:, :-2] @ jnp.asarray(bumps(span)).T, draws, w, PERIOD),
    )


def next_years(years, y):
    """The score of the next year, for a walk of each order."""
    bumps, out = Bumps(years[0], years[-1], CONFIG["spacing"]), {}
    for order in (1, 2):
        law = law_of(years, bumps, order, TAUS[:: CONFIG["every"]])
        when, scores, worths = ahead(
            years,
            y,
            LINE["first_end"],
            lambda _, law=law: law,
            CONFIG["draws_many"],
            KEY,
        )
        out[f"{order}"] = scores.tolist()
        out[f"{order}_worth"] = float(worths.min())
    return dict(years=when.tolist(), **out)


def judge(years, rng):
    """Records whose location moved in a known way: how far off each law's curve is, and its 100-year level in the last year."""
    asked, out = CONFIG["judge"], {}
    m, s, xi = asked["law"]
    laws = dict(
        still=straight(years, years.mean(), 0.0),
        line=straight(years, years.mean(), SD),
        spline=law_of(
            years,
            Bumps(years[0], years[-1], CONFIG["spacing"]),
            2,
            TAUS[:: CONFIG["every"]],
        ),
    )
    ways = truths(years, asked)
    u = rng.uniform(size=(len(ways), asked["records"], len(years)))
    true = m + np.array([v - v.mean() for v in ways.values()])
    y = gev_icdf(jnp.asarray(u), jnp.asarray(true)[:, None], s, xi)
    high = float(gev_return_level(PERIOD, 0.0, s, xi))
    y_all = y.reshape(-1, len(years))
    keys = jax.random.split(KEY, len(y_all))
    for name, law in laws.items():

        def one(asked, law=law):
            v, key = asked
            draws, w = posterior(v, law, CONFIG["draws_many"], key)
            place = draws @ law.place.T
            last = place[:, -1] + gev_return_level(
                PERIOD, 0.0, jnp.exp(draws[:, -2]), draws[:, -1]
            )
            return quantiles(place, w, ENDS), quantiles(last, w, ENDS)

        curves, last = (
            np.asarray(v).reshape(*u.shape[:2], *v.shape[1:])
            for v in jax.lax.map(one, (y_all, keys), batch_size=25)
        )
        for k, way in enumerate(ways):
            off = curves[k, :, 0] - true[k]
            z = last[k] - true[k, -1] - high
            out.setdefault(way, {})[name] = dict(
                off=float(np.sqrt((off**2).mean())),
                bias=np.median(off, 0).tolist(),
                typical=float(np.median(abs(z[:, 0]))),
                low=float((z[:, 2] < 0).mean()),
                high=float((z[:, 1] > 0).mean()),
                inside=float(
                    ((curves[k, :, 1] < true[k]) & (curves[k, :, 2] > true[k])).mean()
                ),
                one=curves[k, asked["shown"]].T.tolist(),
            )
    for k, way in enumerate(ways):
        out[way]["true"] = true[k].tolist()
        out[way]["seen"] = np.asarray(y[k, asked["shown"]]).tolist()
    return out


if __name__ == "__main__":
    years, y = record()
    y = jnp.asarray(y)
    bumps = Bumps(years[0], years[-1], CONFIG["spacing"])
    fine = np.arange(years[0], years[-1] + 0.01, 0.5)
    out = dict(
        spacing=CONFIG["spacing"],
        basis=dict(years=fine.tolist(), bumps=bumps(fine).T.tolist()),
    )
    draws, w = posterior(y, law_of(years, bumps), CONFIG["draws"], KEY)
    out["weights"] = np.asarray(w @ draws[:, :-2]).tolist()
    out["dial"] = dial(years, y, bumps)
    for r in out["dial"]:
        print(
            r["tau"],
            "free",
            round(r["free"], 1),
            np.round(np.array(r["location"])[[0, 25, 50, 71], 0], 1),
            np.round(r["level"][-1], 1),
        )
    out["curves"] = {
        f"{order}": curve(years, y, order, CONFIG["spacing"]) for order in (1, 2)
    }
    out["knots"] = [curve(years, y, 2, h) for h in CONFIG["spacings"]]
    for r in [*out["curves"].values(), *out["knots"]]:
        at = [0, 25, 50, 71, 99, 121]
        print(
            r["spacing"],
            r["bumps"],
            "worth",
            int(r["worth"]),
            "tau",
            np.round(r["tau"], 2),
            "warmed",
            np.round(r["warmed"], 2),
            "slopes",
            np.round(r["changes"], 2).tolist(),
            "faster",
            round(r["faster"], 2),
            "scale",
            np.round(r["scale"], 2),
            "shape",
            np.round(r["shape"], 2),
        )
        print(
            "   ",
            np.round(np.array(r["location"])[at], 1).tolist(),
            "\n   ",
            np.round(np.array(r["level"])[at], 1).tolist(),
        )
    more, tops = later_years(LINE["until"])
    out["ahead"] = next_years(np.append(years, more), np.append(y, tops))
    line = json.loads((HERE / "fits/linear_trend.json").read_text())["ahead"]
    out["ahead"].update(line=line["moves"], still=line["stands"])
    print(
        {
            k: round(float(np.sum(v)), 2)
            for k, v in out["ahead"].items()
            if k[-1] in "12el"
        }
    )
    out["judge"] = judge(years, np.random.default_rng(CONFIG["seed"]))
    for way, r in out["judge"].items():
        print(
            way,
            {
                k: {
                    q: round(v[q], 2)
                    for q in ("off", "typical", "low", "high", "inside")
                }
                for k, v in r.items()
                if k not in ("true", "seen")
            },
        )
    (HERE / "fits/splines.json").write_text(json.dumps(out))
