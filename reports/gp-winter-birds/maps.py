"""The fulmars of January 1984: the ways to the mode, the evidence, the exact posterior, the map, and the total.

pixi run dvc repro reports/gp-winter-birds/dvc.yaml:maps
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from model import (
    BIRD,
    BIRDS,
    CENTRE,
    CRUISE,
    DEGREE,
    HERE,
    JITTER,
    SEED,
    Data,
    Likelihood,
    birds,
    climb,
    exact,
    flat,
    grad_evidence,
    height,
    kernel,
    mode,
    named,
    one_step,
    prior,
    score,
    smooth,
    spread,
    target,
    top,
    walk,
)
from surveys import none

from geobench.tutorials.runs import effective_draws
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAY = CONFIG["day"]  # 18 January, the middle of the cruise
NEAR = CONFIG["near"]  # km from the track
RULES = CONFIG["rules"]
CHAINS = CONFIG["chains"]
STILL = CONFIG[
    "still"
]  # the ship lay still: these are in the archive, but nobody knows the km²


def halved(K, mean, data, extra, how="true"):
    """The path with halved steps, one step at a time, with the length of each."""
    a, f = jnp.zeros(len(data.y)), mean * jnp.ones(len(data.y))
    path, fs = [(float(height(BIRDS, a, f, mean, data, extra)), 0.0, 1.0)], [f]
    for _ in range(100):
        d, s = target(BIRDS, K, mean, f, data, extra, how) - a, 1.0
        while (
            s > 1e-6
            and not float(height(BIRDS, a + s * d, f + s * (K @ d), mean, data, extra))
            > path[-1][0]
        ):
            s /= 2
        if s <= 1e-6:
            break
        a, new = a + s * d, f + s * (K @ d)
        path.append(
            (
                float(height(BIRDS, a, new, mean, data, extra)),
                float(abs(new - f).max()),
                s,
            )
        )
        f = new
        fs.append(f)
        if path[-1][1] < 1e-6:
            break
    return np.array(path), fs


def steps(p, data):
    """The height, the largest move and the field after each step, for every rule."""
    K, out, fields = prior(p, data.where), {}, {}
    for name, (rate, how) in RULES.items():
        path, _, _ = walk(BIRDS, K, p[0], data, p[4], rate, how, most=100)
        out[name] = dict(height=path[:, 0].tolist(), move=path[:, 1].tolist())
        fs, a, f = [], jnp.zeros(len(data.y)), p[0] * jnp.ones(len(data.y))
        for _ in range(min(12, len(path))):
            fs.append(np.asarray(f))
            a, f = one_step(BIRDS, K, p[0], a, f, data, p[4], rate, how)
        fields[name] = np.array(fs)
    for name, how in (("halved", "true"), ("fisher_halved", "fisher")):
        path, fs = halved(K, p[0], data, p[4], how)
        out[name] = dict(
            height=path[:, 0].tolist(),
            move=path[:, 1].tolist(),
            length=path[:, 2].tolist(),
        )
        fields[name] = np.array(fs[:12])
    return out, fields


def parts(p, data):
    """Laplace's evidence as the fit of the readings, the price of leaving the mean, and the width of the hill."""
    a, f, _, _ = top(BIRDS, prior(p, data.where), p[0], data, p[4])
    fit, price = (
        float(BIRDS.log(data.y, f, data.known, p[4]).sum()),
        -0.5 * float(a @ (f - p[0])),
    )
    return (
        fit,
        price,
        float(score(BIRDS, prior(p, data.where), p[0], f, data, p[4])) - fit - price,
    )


def true_evidence(p, data, key, rungs=12, keep=400):
    """log p(y) without an approximation, and its error: from Laplace's Gaussian to the posterior in small steps.

    Between two rungs the ratio of the integrals is a mean over draws (Bennett's rule would need both sides; here the
    mean of the forward and the backward estimate is enough).
    """
    K = prior(p, data.where)
    _, f, _, _ = top(BIRDS, K, p[0], data, p[4])
    S = spread(BIRDS, K, f, data, p[4])
    g, lam = BIRDS.slopes(data.y, f, data.known, p[4])
    base = float(score(BIRDS, K, p[0], f, data, p[4]))
    wrong = jax.jit(
        jax.vmap(
            lambda v: (
                BIRDS.log(data.y, v, data.known, p[4])
                - BIRDS.log(data.y, f, data.known, p[4])
                - g * (v - f)
                + 0.5 * lam * (v - f) ** 2
            ).sum()
        )
    )
    root = jnp.linalg.cholesky(S + 1e-9 * jnp.eye(len(f)))
    t = np.linspace(0, 1, rungs)
    said = []
    for k, power in enumerate(t):
        one = jax.random.fold_in(key, k)
        if power == 0:
            v = f + jax.random.normal(one, (20 * keep, len(f))) @ root.T
        else:
            v = tempered(one, f, S, data, p[4], power, keep)
        said.append(np.asarray(wrong(v)))
    total, noise = 0.0, 0.0
    for a, b, u, w in zip(t[:-1], t[1:], said[:-1], said[1:], strict=True):
        half = (b - a) / 2
        up, down = np.exp(half * (u - u.max())), np.exp(-half * (w - w.min()))
        total += (
            np.log(up.mean()) + half * u.max() - np.log(down.mean()) + half * w.min()
        )
        noise += up.var() / up.mean() ** 2 / effective_draws(
            up
        ) + down.var() / down.mean() ** 2 / effective_draws(down)
    return base, base + total, float(np.sqrt(noise))


def tempered(key, f, S, data, extra, power, keep):
    """Draws of Laplace's Gaussian times (what it got wrong) to the `power`."""
    log = _raised(float(power))
    return exact(log, key, f, S, data, extra, keep=keep, thin=20, warm=1000)


_HELD = {}


def _raised(power):
    """A likelihood whose error against its own site is `power` times that of the birds."""
    if power not in _HELD:
        # exact() only uses log − g (v − f) + ½ λ (v − f)², and g and λ are linear in the log
        _HELD[power] = Likelihood(
            lambda *a: power * BIRDS.log(*a),
            lambda *a: tuple(power * s for s in BIRDS.slopes(*a)),
        )
    return _HELD[power]


def region(data):
    """The places in the sea within reach of the track, as km, and the area of each."""
    with np.load(HERE / "data/places.npz") as file:
        sea = file["sea"]
    km = flat(sea[:, 0], sea[:, 1])
    far = np.sqrt(
        ((km[:, None] - np.asarray(data.where)[None, :, :2]) ** 2).sum(2)
    ).min(1)
    cell = (10 / DEGREE) * (10 / DEGREE / np.cos(np.radians(CENTRE[0])))  # degrees²
    keep = far < NEAR
    return sea[keep], km[keep], cell * DEGREE**2 * np.cos(np.radians(sea[keep, 0]))


def onwards(p, data, km):
    """From the field at the transects to the field at the cells on `DAY`: weights and the root of what stays open."""
    x, new = data.where, jnp.asarray(np.column_stack([km, np.full(len(km), DAY)]))
    L = jnp.linalg.cholesky(prior(p, x))
    cross = kernel(p, x, new)
    A = cho_solve((L, True), cross)
    rest = kernel(p, new, new) - cross.T @ A
    return A, jnp.linalg.cholesky(rest + 1e-6 * jnp.eye(len(km))), jnp.diag(rest)


def totals(p, draws, A, R, area, key):
    noise = jax.random.normal(key, (len(draws), len(area)))
    return np.asarray(jnp.exp(p[0] + (draws - p[0]) @ A + noise @ R.T) @ area)


def said(t):
    return dict(
        mean=float(t.mean()),
        low=float(np.quantile(t, 0.025)),
        middle=float(np.median(t)),
        high=float(np.quantile(t, 0.975)),
    )


def filled(data, number):
    """The survey with the numbers that are missing, as transects without a fulmar between their neighbours."""
    gone = np.setdiff1d(np.arange(1, number.max() + 1), np.concatenate([number, STILL]))
    where = np.column_stack(
        [np.interp(gone, number, np.asarray(data.where)[:, k]) for k in range(3)]
    )
    return gone, Data(
        np.concatenate([data.where, where]),
        np.concatenate([data.y, np.zeros(len(gone))]),
        np.concatenate([data.known, np.full(len(gone), np.median(data.known))]),
    )


if __name__ == "__main__":
    data = jax.tree.map(jnp.asarray, birds())
    p = jnp.asarray(
        next(
            r["p"]
            for r in json.loads((HERE / "fits/surveys.json").read_text())
            if r["cruise"] == CRUISE and r["kind"] == BIRD
        )
    )
    K, alpha, n = prior(p, data.where), float(jnp.exp(p[4])), len(data.y)
    out, arrays = (
        dict(n=n, day=DAY, near=NEAR, p=np.asarray(p).tolist(), **named(p)),
        {},
    )

    paths, fields = steps(p, data)
    out["paths"] = paths
    arrays |= {f"path_{k}": v.astype("f4") for k, v in fields.items()}

    a, f, k, _ = top(BIRDS, K, p[0], data, p[4])
    S = spread(BIRDS, K, f, data, p[4])
    nat, lam, mp, Sp, rounds = smooth(BIRDS, K, p[0], data, p[4])
    _, _, me, Se, rounds_ep = smooth(BIRDS, K, p[0], data, p[4], ep=True)
    out["rounds"] = dict(averaged=int(rounds), moments=int(rounds_ep))
    keys = jax.random.split(jax.random.key(SEED), 8)
    chains = np.stack(
        [
            np.asarray(exact(BIRDS, one, f, S, data, p[4]))
            for one in jax.random.split(keys[0], CHAINS)
        ]
    )
    out["rhat"] = float(
        np.sqrt(1 + chains.mean(1).var(0, ddof=1) / chains.var(1).mean(0)).max()
    )
    out["fresh"] = float(
        sum(min(effective_draws(c[:, j]) for j in range(0, n, 20)) for c in chains)
    )
    draws = chains.reshape(-1, n)
    m, sd = draws.mean(0), draws.std(0)
    g, true = BIRDS.slopes(data.y, f, data.known, p[4])
    arrays |= dict(
        mode=f,
        laplace_sd=jnp.sqrt(jnp.diag(S)),
        averaged=mp,
        averaged_sd=jnp.sqrt(jnp.diag(Sp)),
        averaged_precision=lam,
        averaged_made=nat / lam,
        moments=me,
        moments_sd=jnp.sqrt(jnp.diag(Se)),
        exact=m,
        exact_sd=sd,
        skew=((draws - m) ** 3).mean(0) / sd**3,
        precision=true,
        made=f + g / true,
        slope=g,
    )
    empty = {
        name: none(np.asarray(middle), np.sqrt(np.asarray(jnp.diag(cov))), alpha)
        for name, middle, cov in (
            ("laplace", f, S),
            ("averaged", mp, Sp),
            ("moments", me, Se),
        )
    }
    empty["exact"] = ((1 + 1.4 * np.exp(draws) / alpha) ** -alpha).mean(0)
    arrays |= {f"empty_{k}": v for k, v in empty.items()}
    zero = np.asarray(data.y) == 0
    out["against"] = {
        name: dict(
            mean=float((mid - m).mean()),
            zero=float((mid - m)[zero].mean()),
            more=float((mid - m)[~zero].mean()),
            worst=float(abs(mid - m).max()),
            sd=float((np.sqrt(np.diag(cov)) / sd).mean()),
            chance=float(abs(empty[name] - empty["exact"]).mean()),
            chance_worst=float(abs(empty[name] - empty["exact"]).max()),
        )
        for name, mid, cov in (
            ("laplace", np.asarray(f), np.asarray(S)),
            ("averaged", np.asarray(mp), np.asarray(Sp)),
            ("moments", np.asarray(me), np.asarray(Se)),
        )
    }
    print(json.dumps(out["against"], indent=1), out["rhat"], out["fresh"], flush=True)

    # the map and the total
    sea, km, area = region(data)
    A, R, rest = onwards(p, data, km)
    plain = lambda mid, cov, key: (
        mid
        + jax.random.normal(key, (len(draws), n))
        @ jnp.linalg.cholesky(cov + 1e-9 * jnp.eye(n)).T
    )
    ways = dict(
        exact=jnp.asarray(draws),
        laplace=plain(f, S, keys[1]),
        averaged=plain(mp, Sp, keys[2]),
    )
    sums = {name: totals(p, v, A, R, area, keys[3]) for name, v in ways.items()}
    out["total"] = {name: said(t) for name, t in sums.items()}
    out["total"]["mode"] = float(jnp.exp(p[0] + (f - p[0]) @ A) @ area)
    out["area"], out["cells"] = float(area.sum()), len(area)
    out["raw"] = float(data.y.sum() / data.known.sum())
    arrays |= dict(sea=sea, area=area) | {f"sum_{k}": v for k, v in sums.items()}
    arrays |= {
        f"map_{name}": np.asarray(jnp.median(p[0] + (v - p[0]) @ A, 0))
        for name, v in ways.items()
    }
    arrays["map_sd"] = np.asarray(jnp.sqrt(((ways["exact"] - p[0]) @ A).var(0) + rest))
    print(
        out["area"],
        out["cells"],
        out["raw"],
        json.dumps(out["total"], indent=1),
        flush=True,
    )

    # the numbers that are missing from the archive
    with np.load(HERE / "data/transects.npz") as file:
        number = file["number"][file["cruise"] == CRUISE]
    gone, more = filled(data, number)
    q, _, f2 = climb(BIRDS, more, np.asarray(p))
    more = jax.tree.map(jnp.asarray, more)
    A2, R2, _ = onwards(q, more, km)
    S2 = spread(BIRDS, prior(q, more.where), f2, more, q[4])
    v = (
        f2
        + jax.random.normal(keys[4], (len(draws), len(f2)))
        @ jnp.linalg.cholesky(S2 + 1e-9 * jnp.eye(len(f2))).T
    )
    out["filled"] = dict(
        numbers=gone.tolist(), **said(totals(q, v, A2, R2, area, keys[3]))
    )
    print(len(gone), "numbers missing", out["filled"], flush=True)

    # the evidence along one setting at a time, the others fixed
    lines = {}
    for which, name, low, high in (
        (1, "size", 0.8, 8.0),
        (2, "km", 15.0, 500.0),
        (4, "alpha", 0.4, 40.0),
    ):
        grid = np.geomspace(low, high, 41)
        lines[name] = dict(
            at=grid.tolist(),
            parts=[parts(p.at[which].set(np.log(v)), data) for v in grid],
        )
    judge = [
        dict(
            size=float(s),
            **dict(
                zip(
                    ("laplace", "exact", "error"),
                    true_evidence(
                        p.at[1].set(np.log(s)), data, jax.random.fold_in(keys[5], i)
                    ),
                    strict=True,
                )
            ),
        )
        for i, s in enumerate((1.0, 1.4, 1.9, float(jnp.exp(p[1])), 3.2, 4.2, 5.6))
    ]
    lines["judge"] = judge
    print(json.dumps(judge, indent=1), flush=True)
    # the gradient with and without the way of the mode, against differences
    q = p + jnp.array([0.3, 0.2, 0.2, -0.2, 0.3])
    f = mode(BIRDS, q, data.where, data)[1]
    whole = grad_evidence(q, BIRDS, data.where, data, f)[1]

    def still(q):
        """The same sum with a mode that doesn't move."""
        K = prior(q, data.where)
        a = jnp.linalg.solve(K, jax.lax.stop_gradient(f) - q[0])
        lam = BIRDS.slopes(data.y, f, data.known, q[4])[1]
        return (
            height(BIRDS, a, f, q[0], data, q[4])
            - 0.5 * jnp.linalg.slogdet(jnp.eye(n) + K * lam)[1]
        )

    ends = lambda s: float(
        score(
            BIRDS,
            prior(s, data.where),
            s[0],
            mode(BIRDS, s, data.where, data)[1],
            data,
            s[4],
        )
    )
    lines["gradient"] = dict(
        whole=whole.tolist(),
        still=jax.grad(still)(q).tolist(),
        differences=[
            (ends(q.at[i].add(1e-4)) - ends(q.at[i].add(-1e-4))) / 2e-4
            for i in range(5)
        ],
    )
    print(lines["gradient"], flush=True)
    out["evidence"] = lines
    (HERE / "fits/maps.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/maps.npz", **{k: np.asarray(v) for k, v in arrays.items()}
    )
