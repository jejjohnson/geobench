"""How the number of lows that pass a place follows the NAO: effects, chances, scores on hidden winters, what is left of the spread, and a map. Writes `fits/fit.json` and `fits/draws.npz`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from lows import CONFIG as KEPT
from lows import (
    ENDS,
    HERE,
    MONTHS,
    WINTERS,
    by_month,
    columns,
    fit_rate,
    fixes,
    log_joint,
    months,
    passes,
    spread,
)
from numpyro.infer import MCMC, NUTS
from scipy import stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
Z = stats.norm.ppf([0.5, *ENDS[1:]])  # of a normal law
LAWS = {"month": [], "nao": ["nao"], "both": ["nao", "ea"], "before": ["before"]}


def sampled(x, n):
    """Draws of the coefficients by NUTS."""
    start, _ = fit_rate(x, n)
    run = MCMC(
        NUTS(potential_fn=lambda b: -log_joint(b, x, n)),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    key = jax.random.PRNGKey(CONFIG["seed"])
    run.run(key, init_params=jnp.tile(start, (CONFIG["chains"], 1)))
    return np.asarray(run.get_samples())


def three(values):
    return np.quantile(values, ENDS).tolist()


def score(table, n, names):
    """The log-probability of winters that were left out, up to a constant that every rate shares."""
    x = columns(table, names)
    fold = ((table.winter - KEPT["winters"][0]) * CONFIG["folds"] // WINTERS).to_numpy()
    each = []
    for i in range(CONFIG["folds"]):
        beta, _ = fit_rate(x[fold != i], n[fold != i])
        log_rate = x[fold == i] @ np.asarray(beta)
        each.append((n[fold == i] * log_rate - np.exp(log_rate)).sum())
    return np.array(each)


def left(table, n, names, rng):
    """The spread that is left once the rate is fitted, and the usual spread of counts that do come from it, each refitted."""
    x = columns(table, names)
    expected = np.exp(x @ np.asarray(fit_rate(x, n)[0]))
    drawn = rng.poisson(expected, (CONFIG["simulated"], len(n)))
    again = jax.vmap(lambda k: jnp.exp(x @ fit_rate(x, k)[0]))(
        jnp.asarray(drawn, float)
    )
    usual = spread(drawn, np.asarray(again), x.shape[1])
    own = float(spread(n, expected, x.shape[1]))
    return dict(spread=own, usual=three(usual), p=float((usual >= own).mean()))


def thirds(table, n, fitted):
    """The mean count and the mean fitted rate in months with a low, a middle and a high NAO, with the range of a Poisson mean."""
    which = np.digitize(table.nao, CONFIG["thirds"])
    out = []
    for i in range(3):
        k = n[which == i]
        law = stats.gamma(k.sum() + 0.5, scale=1 / len(k))
        out.append(
            dict(
                months=len(k),
                nao=float(table.nao[which == i].mean()),
                mean=float(k.mean()),
                fitted=float(fitted[which == i].mean()),
                range=law.ppf(ENDS[1:]).tolist(),
            )
        )
    return out


def one_place(table, rows, place, rng):
    n = by_month(passes(rows, place), table)
    x = columns(table, ["nao"])
    draws, both = sampled(x, n), sampled(columns(table, LAWS["both"]), n)
    k = len(MONTHS)
    # an average winter month: the mean over the four
    level = np.exp(draws[:, :k]).mean(1)
    at = {str(v): level * np.exp(draws[:, k] * v) for v in CONFIG["at"]}
    scores = {law: score(table, n, names) for law, names in LAWS.items()}
    found = dict(
        lows=int(n.sum()),
        counts=n.tolist(),
        effect=three(np.exp(draws[:, k])),
        coefficients=dict(mean=draws.mean(0).tolist(), sd=draws.std(0).tolist()),
        ea=dict(nao=three(np.exp(both[:, k])), ea=three(np.exp(both[:, k + 1]))),
        level=three(level),
        at={v: three(r) for v, r in at.items()},
        many={v: three(stats.poisson.sf(CONFIG["many"] - 1, r)) for v, r in at.items()},
        many_seen=[int((n >= CONFIG["many"]).sum()), len(n)],
        thirds=thirds(table, n, np.exp(x @ draws.mean(0))),
        scores={
            law: dict(
                gain=float((v - scores["month"]).sum()),
                better=int((v > scores["month"]).sum()),
            )
            for law, v in scores.items()
        },
        left={law: left(table, n, LAWS[law], rng) for law in ("month", "nao", "both")},
        near={
            str(r): dict(lows=int(m.sum()), effect=float(np.exp(fit_rate(x, m)[0][k])))
            for r in CONFIG["nears"]
            for m in [by_month(passes(rows, place, r), table)]
        },
    )
    return found, np.stack([level, np.exp(draws[:, k])])


def everywhere(table, rows):
    """The same effect on all the lows of the box, wherever they go."""
    n = by_month(rows.groupby("track").first(), table)
    beta, cov = fit_rate(columns(table, ["nao"]), n)
    ends = float(beta[-1]) + float(jnp.sqrt(cov[-1, -1])) * Z
    return dict(lows=int(n.sum()), effect=np.exp(ends).tolist())


def effect_map(table, rows):
    """The effect of the NAO on the lows round each point of a grid, with a normal law around the most likely value."""
    m, x, out = CONFIG["map"], columns(table, ["nao"]), []
    for lat in np.arange(m["south"], m["north"] + 1e-9, m["step"]):
        for lon in np.arange(m["west"], m["east"] + 1e-9, m["step"]):
            n = by_month(passes(rows, (lat, lon)), table)
            if n.sum() < m["fewest"]:
                continue
            beta, cov = fit_rate(x, n)
            ends = np.exp(float(beta[-1]) + float(jnp.sqrt(cov[-1, -1])) * Z)
            out.append(dict(lat=lat, lon=lon, lows=int(n.sum()), effect=ends.tolist()))
    return out


if __name__ == "__main__":
    table, rows = months(), fixes()
    rng = np.random.default_rng(CONFIG["seed"])
    places = {k: one_place(table, rows, v, rng) for k, v in KEPT["places"].items()}
    out = dict(
        months=len(table),
        winters=WINTERS,
        nao=dict(
            mean=float(table.nao.mean()),
            sd=float(table.nao.std()),
            ends=[float(table.nao.min()), float(table.nao.max())],
        ),
        together=float(np.corrcoef(table.nao, table.ea)[0, 1]),
        stays=float(np.corrcoef(table.nao, table.before)[0, 1]),
        places={k: v[0] for k, v in places.items()},
        everywhere=everywhere(table, rows),
        map=effect_map(table, rows),
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    # the lows of an average winter month, and the effect, for each draw
    np.savez_compressed(HERE / "fits/draws.npz", **{k: v[1] for k, v in places.items()})
    for k, v in out["places"].items():
        print(k, {a: b for a, b in v.items() if a != "counts"})
    print({k: v for k, v in out.items() if k not in ("places", "map")}, len(out["map"]))
