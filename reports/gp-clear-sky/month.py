"""One month of looks from Sentinel-2: three ways to the posterior against exact draws, the climb to the bound, and what the map says about all other days.

pixi run dvc repro reports/gp-clear-sky/dvc.yaml:month
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.stats import norm
from model import (
    HERE,
    SEED,
    average,
    best,
    climb_sites,
    exact,
    looks,
    matern,
    named,
    places,
    prior,
    regression,
    sky,
    solve,
    true_evidence,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CHAINS = CONFIG["chains"]
MONTHS = {name: range(*days) for name, days in CONFIG["months"].items()}
WAYS = "vi", "ep", "laplace"
THIN = CONFIG["thin"]  # every second pixel, in both directions
AHEAD = CONFIG[
    "ahead"
]  # looks: the two orbits overlap in a strip that both see in February and March


def flat_out(L, p, y, start, rounds=400):
    """The best Gaussian without any covariance between the looks (mean-field): its mean, its variances and its bound."""
    K, nat, lam = L @ L.T, *start
    alone = jnp.diag(jnp.linalg.inv(K))
    for _ in range(rounds):
        m = regression(L, p[0], nat, lam)[0]
        _, g, h = average(y, m, 1 / (alone + lam))
        nat, lam = nat + 0.5 * (g - h * m - nat), lam + 0.5 * (-h - lam)
    m = regression(L, p[0], nat, lam)[0]
    v = 1 / (alone + lam)
    kl = 0.5 * (
        (v * alone).sum()
        + ((m - p[0]) @ cho_solve((L, True), m - p[0]))
        - len(y)
        + 2 * jnp.log(jnp.diag(L)).sum()
        - jnp.log(v).sum()
    )
    return m, v, float(average(y, m, v)[0].sum() - kl)


# ---- the climb
def steps(L, p, y, rate, rounds=60):
    """The bound after each natural-gradient step."""
    s, out = (jnp.zeros(len(y)),) * 2, []
    for _ in range(rounds):
        nat, lam, _, _, value, *_ = climb_sites(
            L, p[0], y, rate, most=1, tol=0.0, start=s
        )
        s = nat, lam
        out.append(float(value))
    return out


def plain(L, p, y, white, lr, rounds):
    """The bound along Adam on a mean and a Cholesky factor, N + N (N + 1) / 2 numbers. `white`: both are in the round coordinates f = mean + L u."""
    n = len(y)

    def height(q):
        u, T = q[0], jnp.tril(q[1])
        if white:
            m, v = p[0] + L @ u, ((L @ T) ** 2).sum(1)
        else:
            m, v = u, (T**2).sum(1)
            u, T = (
                solve_triangular(L, u - p[0], lower=True),
                solve_triangular(L, T, lower=True),
            )
        return (
            average(y, m, v)[0].sum()
            - 0.5 * ((T**2).sum() + u @ u - n)
            + jnp.log(abs(jnp.diag(T))).sum()
        )

    def go(state, i):
        q, a, b = state
        value, up = jax.value_and_grad(height)(q)
        a, b = (
            jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, a, up),
            jax.tree.map(lambda b, g: 0.999 * b + 0.001 * g**2, b, up),
        )
        move = lambda q, a, b: (
            q
            + lr
            * a
            / (1 - 0.9 ** (i + 1))
            / (jnp.sqrt(b / (1 - 0.999 ** (i + 1))) + 1e-8)
        )
        return (jax.tree.map(move, q, a, b), a, b), value

    q = (jnp.zeros(n), jnp.eye(n)) if white else (p[0] * jnp.ones(n), L)
    zero = jax.tree.map(jnp.zeros_like, q)
    return np.asarray(
        jax.jit(lambda s: jax.lax.scan(go, s, jnp.arange(rounds))[1])((q, zero, zero))
    ).tolist()


# ---- at the looks
def study(p, d, key):
    x, day, y = map(jnp.asarray, d[:3])
    n, L = len(y), jnp.linalg.cholesky(prior(p, x, day))
    chains = np.stack(
        [np.asarray(exact(k, L, p, y)[0]) for k in jax.random.split(key, CHAINS)]
    )
    draws = chains.reshape(-1, n)
    mean, sd = draws.mean(0), draws.std(0)
    fits = {w: solve(w, L, p, y) for w in WAYS}
    total, error = true_evidence(jax.random.fold_in(key, 1), L, p, y)
    m, v, value = flat_out(L, p, y, fits["vi"][3:5])
    out = dict(
        n=n,
        clear=int((d.y > 0).sum()),
        p=np.asarray(p).tolist(),
        **named(p),
        exact=float(total),
        error=error,
        rhat=float(
            np.sqrt(1 + chains.mean(1).var(0, ddof=1) / chains.var(1).mean(0)).max()
        ),
        against={},
    )
    clear, one = np.asarray(d.y) > 0, np.asarray(d.day) == 19
    arrays = dict(
        exact=mean,
        exact_sd=sd,
        skew=((draws - mean) ** 3).mean(0) / sd**3,
        y=d.y,
        day=d.day,
        place=d.place,
        lam=fits["vi"][4],
        nat=fits["vi"][3],
    )
    ways = {
        w: (np.asarray(f[0]), np.asarray(f[1]), float(f[2])) for w, f in fits.items()
    } | dict(alone=(np.asarray(m), np.diag(np.asarray(v)), value))
    for w, (middle, S, value) in ways.items():
        s, off = np.sqrt(np.diag(S)), middle - mean
        chance, true = norm.cdf(middle / np.sqrt(1 + s**2)), norm.cdf(draws).mean(0)
        of = lambda pick, S=S: float(
            np.sqrt(S[np.ix_(pick, pick)].sum()) / draws[:, pick].sum(1).std()
        )
        out["against"][w] = dict(
            value=value,
            rms=float(np.sqrt((off**2).mean())),
            worst=float(abs(off).max()),
            clear=float(off[clear].mean()),
            cloudy=float(off[~clear].mean()),
            sd=float((s / sd).mean()),
            sd_low=float((s / sd).min()),
            sd_high=float((s / sd).max()),
            total=of(np.arange(n)),
            one_day=of(np.flatnonzero(one)),
            chance=float(abs(chance - true).mean()),
            chance_worst=float(abs(chance - true).max()),
        )
        arrays |= {w: middle, f"{w}_sd": s}
    print(json.dumps(out, indent=1), flush=True)
    return out, arrays, L, draws, ways


# ---- on the map
def onto(p, x, L, km, middle, S):
    """Mean and covariance of `mean + map` at new places."""
    A = cho_solve((L, True), matern(p[1], p[2], x, km)).T
    C = matern(p[1], p[2], km, km) - A @ matern(p[1], p[2], x, km) + A @ S @ A.T
    return p[0] + A @ (middle - p[0]), C


def on_a_day(p, f):
    """The chance of a clear sky on a new day, if the map is f: the weather is averaged out."""
    return norm.cdf(f / jnp.sqrt(1 + jnp.exp(2 * p[3])))


def country(p, d, L, draws, ways, km, key):
    """The chance of a clear sky everywhere, and the share of the country that is clear on an average day."""
    x, km = jnp.asarray(d.where), jnp.asarray(km)
    A = cho_solve((L, True), matern(p[1], p[2], x, km)).T
    rest = jnp.linalg.cholesky(
        matern(p[1], p[2], km, km)
        - A @ matern(p[1], p[2], x, km)
        + 1e-6 * jnp.eye(len(km))
    )
    a, b = jax.random.split(key)
    noise, unit = (
        jax.random.normal(a, (len(draws), len(km))) @ rest.T,
        jax.random.normal(b, draws.shape),
    )
    say, out = {}, {}
    for w, v in (
        dict(exact=jnp.asarray(draws))
        | {
            w: m + unit @ jnp.linalg.cholesky(S + 1e-10 * jnp.eye(len(m))).T
            for w, (m, S, _) in ways.items()
        }
    ).items():
        chance = on_a_day(p, p[0] + (v - p[0]) @ A.T + noise)
        share = np.asarray(chance.mean(1))
        say[w] = dict(
            share=float(np.median(share)),
            low=float(np.quantile(share, 0.025)),
            high=float(np.quantile(share, 0.975)),
            sd=float(share.std()),
        )
        out |= {
            f"chance_{w}": chance.mean(0),
            f"chance_sd_{w}": chance.std(0),
            f"share_{w}": share,
            f"wait_{w}": jnp.median(jnp.log(0.1) / jnp.log1p(-chance), 0),
        }
        if w == "vi":  # the chance that all of the first k looks are cloudy
            out["missed"] = jnp.stack(
                [((1 - chance) ** k).mean(0) for k in range(AHEAD + 1)]
            )
    return say, {k: np.asarray(v) for k, v in out.items()}


# ---- all other days
def scores(chance, clear):
    """Log score and Brier score of one number per pixel, for each day."""
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    return np.log(np.where(clear == 1, chance, 1 - chance)).mean(1), (
        (clear - chance) ** 2
    ).mean(1)


def judged(s, at, cells, days, start):
    """Fit to the looks of one month, then predict every pixel on all days of the season on which Sentinel-2 didn't come in this month."""
    d = looks(s, at, days)
    x, day, y = map(jnp.asarray, d[:3])
    km = jnp.asarray(s.km[cells])
    used = np.unique(d.day).astype(int)
    rest = np.array(
        [k for k in range(91) if k not in used and np.isfinite(s.clear[k, 1, 0])]
    )
    clear = s.clear[rest, 1][:, cells]
    hits, count = (
        np.bincount(d.place[d.y > 0], minlength=len(at)),
        np.bincount(d.place, minlength=len(at)),
    )
    all_ = hits.sum() / count.sum()
    near = ((s.km[cells][:, None] - s.km[at][None]) ** 2).sum(2)
    five = np.argsort(near, 1)[:, :5]
    chances = dict(
        share=np.full(len(cells), all_),
        nearest=((hits + 2 * all_) / (count + 2))[near.argmin(1)],
        five=(hits[five].sum(1) + 2 * all_) / (count[five].sum(1) + 2),
    )
    out = dict(n=len(d.y), days=len(rest), settings={}, scores={}, shares={})
    kinds = {w: (w, lambda p: prior(p, x, day), (0, 1, 2, 3, 4)) for w in WAYS} | dict(
        no_weather=("vi", lambda p: prior(p.at[3].set(-9.0), x, day), (0, 1, 2))
    )
    for name, (w, prior_of, free) in kinds.items():
        p, value = best(w, d.y, prior_of, start, free)
        if name == "no_weather":
            p = p.at[3].set(-9.0)
        L = jnp.linalg.cholesky(prior(p, x, day))
        m, S, *_ = solve(w, L, p, y)
        f, C = onto(p, x, L, km, m, S)
        chances[name] = np.asarray(
            norm.cdf(f / jnp.sqrt(1 + jnp.diag(C) + jnp.exp(2 * p[3])))
        )
        draws = on_a_day(
            p,
            f
            + jax.random.normal(jax.random.key(CONFIG["seed"]), (2000, len(km)))
            @ jnp.linalg.cholesky(C + 1e-6 * jnp.eye(len(km))).T,
        ).mean(1)
        out["settings"][name], out["shares"][name] = (
            dict(value=value, **named(p)),
            [float(q) for q in jnp.quantile(draws, jnp.array([0.025, 0.5, 0.975]))],
        )
    season = np.nanmean(s.clear[:, 1][:, cells], 0)
    logs = {k: scores(c, clear) for k, c in chances.items()}
    for k, c in chances.items():
        out["scores"][k] = dict(
            nats=float(logs[k][0].mean()),
            brier=float(logs[k][1].mean()),
            map=float(np.sqrt(((c - season) ** 2).mean())),
            against=(logs[k][0] - logs["vi"][0]).tolist(),
        )
    edges = np.linspace(0, 1, 11)
    bins = np.clip(np.digitize(chances["vi"], edges) - 1, 0, 9)
    out["reliable"] = [
        (
            float(chances["vi"][bins == b].mean()),
            float(clear[:, bins == b].mean()),
            int((bins == b).sum()),
        )
        for b in range(10)
        if (bins == b).sum() > 20
    ]
    print(
        json.dumps({k: v for k, v in out.items() if k != "scores"}),
        {
            k: {a: round(b, 4) for a, b in v.items() if a != "against"}
            for k, v in out["scores"].items()
        },
        flush=True,
    )
    return out


def along(d, p, which, grid, which_judged, key):
    """Three numbers for log p(y) along one setting, the others fixed, and the exact one at some of them."""
    x, day, y = map(jnp.asarray, d[:3])
    out = []
    for i, value in enumerate(grid):
        q = p.at[which].set(np.log(value))
        L = jnp.linalg.cholesky(prior(q, x, day))
        out.append(
            dict(at=float(value), **{w: float(solve(w, L, q, y)[2]) for w in WAYS})
        )
        if i in which_judged:
            out[-1]["exact"], out[-1]["error"] = true_evidence(
                jax.random.fold_in(key, i), L, q, y
            )
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    s = sky()
    at = places(s)
    d = looks(s, at)
    x, day, y = map(jnp.asarray, d[:3])
    keys = jax.random.split(jax.random.key(SEED), 6)
    own = {w: best(w, d.y, lambda p: prior(p, x, day)) for w in WAYS}
    p = own["vi"][0]
    cells = np.flatnonzero((s.grid % THIN == 0).all(1))
    said = dict(
        cells=len(cells),
        places=len(at),
        pixels=len(s.lat),
        season=float(np.nanmean(s.clear[:, 1])),
        month=float(np.nanmean(s.clear[:31, 1])),
        whole=float(np.nanmean(s.whole)),
        days=int(np.isfinite(s.clear[:, 1, 0]).sum()),
    )
    said["own"] = {}
    for i, (w, (q, value)) in enumerate(own.items()):
        L = jnp.linalg.cholesky(prior(q, x, day))
        said["own"][w] = dict(
            value=value,
            **named(q),
            all={v: float(solve(v, L, q, y)[2]) for v in WAYS},
            exact=true_evidence(jax.random.fold_in(keys[0], i), L, q, y),
        )
        print(w, said["own"][w], flush=True)
    said["main"], arrays, L, draws, ways = study(p, d, keys[1])
    said["country"], more = country(p, d, L, draws, ways, s.km[cells], keys[2])
    print(said["country"], flush=True)
    top = said["main"]["against"]["vi"]["value"]
    said["natural"] = {str(r): steps(L, p, y, r) for r in (1.0, 0.7, 0.5, 0.2, 0.1)}
    said["plain"] = {}
    for white in (True, False):
        for lr in (0.003, 0.01, 0.03):
            path = plain(L, p, y, white, lr, 2000)
            near = np.flatnonzero(np.array(path) > top - 0.1)
            said["plain"][f"{'white' if white else 'raw'}_{lr}"] = dict(
                path=path[:100] + path[100::10],
                near=int(near[0]) if len(near) else None,
                best=max(path),
            )
            print(white, lr, near[:1], max(path), flush=True)
    said["near"] = {
        r: int(np.flatnonzero(np.array(v) > top - 0.1)[0]) + 1
        if max(v) > top - 0.1
        else None
        for r, v in said["natural"].items()
    }
    said["along"] = dict(
        weather=along(d, p, 3, np.geomspace(0.5, 8, 21), range(0, 21, 4), keys[3]),
        map=along(d, p, 1, np.geomspace(0.4, 6, 21), range(0, 21, 4), keys[4]),
    )
    said["judged"] = {
        k: judged(s, at, cells, days, np.asarray(p)) for k, days in MONTHS.items()
    }
    # February and March: the share of the country that was clear in at least one look so far, forecast and true
    seen, tries, once = np.zeros(len(cells), bool), np.zeros(len(cells), int), []
    for (k, t), mine in zip(s.passes, s.looks, strict=True):
        if k >= 31 and np.isfinite(s.clear[k, t, 0]):
            seen |= mine[cells] & (s.clear[k, t, cells] == 1)
            tries += mine[cells]
            forecast = lambda miss: float(1 - miss[tries, np.arange(len(cells))].mean())
            once.append(
                dict(
                    day=int(k),
                    true=float(seen.mean()),
                    vi=forecast(more["missed"]),
                    share=forecast(
                        (1 - (d.y > 0).mean()) ** np.arange(AHEAD + 1)[:, None]
                        * np.ones(len(cells))
                    ),
                )
            )
    said["once"] = once
    season = dict(
        season=np.nanmean(s.clear[:, 1][:, cells], 0),
        whole=np.nanmean(s.whole[:, cells], 0),
        lat=s.lat[cells],
        lon=s.lon[cells],
        place_lat=s.lat[at],
        place_lon=s.lon[at],
        place_hits=np.bincount(d.place[d.y > 0], minlength=len(at)),
        place_looks=np.bincount(d.place, minlength=len(at)),
    )
    (HERE / "fits/month.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(
        HERE / "fits/month.npz",
        **{k: np.asarray(v) for k, v in (arrays | more | season).items()},
    )
