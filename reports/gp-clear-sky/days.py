"""How much of the country is clear on one day, from one look at each of the places? All days of the season, and three ways to the settings.

pixi run dvc repro reports/gp-clear-sky/dvc.yaml:days
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from jax.scipy.stats import norm
from model import (
    BOX,
    HERE,
    JITTER,
    SEED,
    best,
    climb_sites,
    exact,
    matern,
    named,
    places,
    sky,
    solve,
    true_evidence,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WAYS = "vi", "ep", "laplace"
RATES = CONFIG["rates"]
FEW = CONFIG["few"]  # clear or cloudy places
START = np.array([*CONFIG["start"][:2], np.log(CONFIG["start"][2])])


def path(L, p, y, rate, rounds=150):
    """How far the sites still move after the last round, the number of rounds until they don't, and the largest fall of the bound."""
    s, last, falls = (jnp.zeros(len(y)),) * 2, -np.inf, 0.0
    for k in range(rounds):
        nat, lam, _, _, value, _, move = climb_sites(
            L, p[0], y, rate, most=1, tol=0.0, start=s
        )
        s, falls, last = (nat, lam), max(falls, last - float(value)), float(value)
        if move < 1e-6:
            break
    return dict(rounds=k + 1, move=float(move), falls=falls)


def one(day):
    s = sky()
    at = places(s)
    seen, truth = s.clear[day, 1, at], s.clear[day, 1]
    n, clear = len(at), int(np.nansum(seen))
    if not np.isfinite(truth[0]) or min(clear, n - clear) < FEW:
        return dict(day=day, clear=clear, share=float(truth.mean()), fits=None)
    x, y, km = jnp.asarray(s.km[at]), jnp.asarray(2 * seen - 1), jnp.asarray(s.km[::12])
    prior_of = lambda p: matern(p[1], p[2], x, x) + JITTER * jnp.eye(n)
    out = dict(day=day, n=n, clear=clear, share=float(truth.mean()), fits={}, rounds={})
    key = jax.random.fold_in(jax.random.key(SEED), day)
    for i, w in enumerate(WAYS):
        p, value = best(w, y, prior_of, START, (0, 1, 2))
        L = jnp.linalg.cholesky(prior_of(p))
        m, S, _, _, _, move = solve(w, L, p, y)
        A = cho_solve((L, True), matern(p[1], p[2], x, km)).T
        f, C = (
            p[0] + A @ (m - p[0]),
            matern(p[1], p[2], km, km) - A @ matern(p[1], p[2], x, km) + A @ S @ A.T,
        )
        draws = (
            f
            + jax.random.normal(key, (4000, len(km)))
            @ jnp.linalg.cholesky(C + 1e-6 * jnp.eye(len(km))).T
        )
        share, chance = (
            np.asarray(norm.cdf(draws).mean(1)),
            np.asarray(norm.cdf(f / jnp.sqrt(1 + jnp.diag(C)))),
        )
        others = {v: solve(v, L, p, y) for v in WAYS}
        judge, error = true_evidence(jax.random.fold_in(key, i), L, p, y, keep=800)
        out["fits"][w] = dict(
            **named(p),
            p=np.asarray(p).tolist(),
            value=value,
            move=float(move),
            edge=[
                k
                for k, (v, b) in enumerate(zip(p, BOX, strict=False))
                if min(abs(float(v) - np.array(b))) < 1e-3
            ],
            says={v: float(o[2]) for v, o in others.items()},
            exact=judge,
            error=error,
            middle=float(share.mean()),
            low=float(np.quantile(share, 0.025)),
            high=float(np.quantile(share, 0.975)),
            brier=float(((chance - s.clear[day, 1, ::12]) ** 2).mean()),
        )
        if w == "vi":
            draws = np.asarray(exact(jax.random.fold_in(key, 9), L, p, y)[0])
            mean, sd = draws.mean(0), draws.std(0)
            for v, o in others.items():
                width = np.sqrt(np.asarray(jnp.diag(o[1])))
                out["fits"].setdefault("gap", {})[v] = dict(
                    worst=float(abs(np.asarray(o[0]) - mean).max()),
                    rms=float(np.sqrt(((np.asarray(o[0]) - mean) ** 2).mean())),
                    sd=float((width / sd).mean()),
                    total=float(np.sqrt(float(o[1].sum())) / draws.sum(1).std()),
                )
            out["rounds"] = {str(r): path(L, p, y, r) for r in RATES}
            # a field that is five times larger is a harder climb
            wide = p.at[1].add(np.log(5.0))
            out["rounds_wide"] = {
                str(r): path(jnp.linalg.cholesky(prior_of(wide)), wide, y, r)
                for r in RATES
            }
    return out


if __name__ == "__main__":
    rows = run_jobs(one, [(d,) for d in range(91)], tasks_per_process=8)
    (HERE / "fits/days.json").write_text(json.dumps(rows, indent=1))
    kept = [r for r in rows if r["fits"]]
    print(
        len(kept),
        "days; the count of clear places is off by",
        np.sqrt(np.mean([(r["clear"] / r["n"] - r["share"]) ** 2 for r in kept])),
    )
    for w in WAYS:
        f = [r["fits"][w] for r in kept]
        off, inside = (
            [q["middle"] - r["share"] for q, r in zip(f, kept, strict=True)],
            [q["low"] < r["share"] < q["high"] for q, r in zip(f, kept, strict=True)],
        )
        print(
            w,
            "share off",
            np.sqrt(np.mean(np.square(off))),
            "inside",
            np.mean(inside),
            "brier",
            np.mean([q["brier"] for q in f]),
            "says minus exact",
            np.quantile([q["value"] - q["exact"] for q in f], [0, 0.5, 1]),
            "size > 10:",
            sum(q["size"] > 10 for q in f),
            "km < 12:",
            sum(q["km"] < 12 for q in f),
        )
