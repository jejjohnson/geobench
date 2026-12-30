"""Two records of tutorial 11.3 on which expectation propagation went wrong, and why.

The ships' thermometers of January 1984 have Student-t noise, so a site may have a negative precision. And in 7 of the
268 seabird surveys EP gave no number, because one large count fits between two nodes of the rule for the moments.

    pixi run dvc repro reports/gp-smoke-day/dvc.yaml:others
"""

import importlib.util
import json

import jax
import jax.numpy as jnp
import numpy as np
from model import HERE, SEED, alone, cavity, regression

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


_spec = importlib.util.spec_from_file_location(
    "winter", HERE.parent / "gp-winter-birds/model.py"
)
winter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(winter)
FITS = winter.HERE / "fits"
FLOOR = CONFIG["floor"]
GRID = jnp.linspace(*CONFIG["grid"])


def on_grid(log, mc, vc, reach=12.0):
    """The mean, the variance and log Z of N(mc, vc) times exp(log(f)), on a fine grid for each reading."""
    f = mc[:, None] + reach * jnp.sqrt(vc)[:, None] * GRID
    both = log(f) - 0.5 * (f - mc[:, None]) ** 2 / vc[:, None]
    share = jax.nn.softmax(both, 1)
    m = (share * f).sum(1)
    step = reach * jnp.sqrt(vc) * (GRID[1] - GRID[0])
    return (
        m,
        (share * (f - m[:, None]) ** 2).sum(1),
        jax.nn.logsumexp(both, 1) + jnp.log(step) - 0.5 * jnp.log(2 * jnp.pi * vc),
    )


def on_nodes(log, mc, vc):
    """The same mean and variance by Gauss-Hermite with 40 nodes that stand on the cavity."""
    f = mc[:, None] + jnp.sqrt(vc)[:, None] * winter.NODES
    share = jax.nn.softmax(log(f) + jnp.log(winter.WEIGHTS), 1)
    m = (share * f).sum(1)
    return m, (share * (f - m[:, None]) ** 2).sum(1), None


def propagate(log, L, mean, floor, rate=0.5, most=300, rule=on_grid, below="drop"):
    """EP for any likelihood. `below` says what a site under the `floor` does.

    "drop": it loses its reading, as in 11.3. "keep": it keeps its information, as pyrox did before its PR 755.
    "centre": its information is computed from the floored precision, so that the mean still matches, as in pyrox now.
    """
    n = len(L)

    @jax.jit
    def new(nat, lam):
        m, S, whole = regression(L, mean, nat, lam)
        mc, vc = cavity(m, jnp.diag(S), nat, lam)
        a, b, z = rule(log, mc, vc)
        A, N = 1 / b - 1 / vc, a / b - mc / vc
        ok = A > floor
        under = {"drop": 0.0, "keep": N, "centre": a * (floor + 1 / vc) - mc / vc}[
            below
        ]
        return (
            jnp.where(ok, N, under),
            jnp.where(ok, A, floor),
            m,
            S,
            vc.min(),
            b.min(),
            None if z is None else whole + (z - alone(mc, vc, nat, lam)).sum(),
        )

    nat, lam, story = jnp.zeros(n), jnp.zeros(n), []
    for k in range(most):
        N, A, m, S, least, narrow, z = new(nat, lam)
        moved = float(jnp.maximum(abs(N - nat).max(), abs(A - lam).max()))
        story.append((float(least), float(narrow)))
        if not np.isfinite(moved) or moved < 1e-8:
            break
        nat, lam = nat + rate * (N - nat), lam + rate * (A - lam)
    return dict(
        nat=nat,
        lam=lam,
        m=m,
        S=S,
        rounds=k + 1,
        moved=moved,
        evidence=None if z is None else float(z),
        story=story,
    )


def ships():
    from_before = json.loads((FITS / "ships.json").read_text())
    p = jnp.asarray(from_before["p"])
    data = jax.tree.map(jnp.asarray, winter.water()[0])
    with np.load(FITS / "ships.npz") as file:
        true, sd = file["exact"], file["exact_sd"]
    L = jnp.linalg.cholesky(winter.prior(p, data.where))
    log = lambda f: winter.WATER.log(data.y[:, None], f, 0.0, p[4])
    out, arrays = (
        dict(
            n=len(data.y),
            laplace=from_before["against"]["true"],
            scale=float(jnp.exp(p[4])),
            against={},
        ),
        dict(y=data.y, exact=true, exact_sd=sd),
    )
    for name, floor, below in (
        ("floor", FLOOR, "drop"),
        ("clamp", FLOOR, "keep"),
        ("centre", FLOOR, "centre"),
        ("free", -jnp.inf, "drop"),
    ):
        for rate in (1.0, 0.5, 0.2):
            r = propagate(log, L, p[0], floor, rate, below=below)
            off, ratio = (
                np.asarray(r["m"]) - true,
                np.sqrt(np.asarray(jnp.diag(r["S"]))) / sd,
            )
            out["against"][f"{name}_{rate}"] = dict(
                rounds=r["rounds"],
                moved=r["moved"],
                evidence=r["evidence"],
                negative=int((r["lam"] <= max(floor, 0) * 1.001).sum()),
                least=float(r["lam"].min()),
                rms=float(np.sqrt((off**2).mean())),
                worst=float(abs(off).max()),
                sd=float(ratio.mean()),
                sd_low=float(ratio.min()),
                sd_high=float(ratio.max()),
            )
        arrays |= {f"{name}_mean": r["m"], f"{name}_precision": r["lam"]}
        out[f"{name}_sites"] = int((r["lam"] < 0).sum())
    return out, arrays


def surveys():
    """The surveys without a number in 11.3: the first site that breaks, and EP with moments from a grid."""
    out = []
    for r in json.loads((FITS / "surveys.json").read_text()):
        if np.isfinite(np.float64(r["against"]["moments"]["worst"])):
            continue
        data, p = (
            jax.tree.map(jnp.asarray, winter.birds(r["cruise"], r["kind"])),
            jnp.asarray(r["p"]),
        )
        K = winter.prior(p, data.where)
        L = jnp.linalg.cholesky(K)
        log = lambda f, data=data, p=p: jax.vmap(
            lambda y, f, a: winter.BIRDS.log(y, f, a, p[4])
        )(data.y, f, data.known)
        bad, good = (
            propagate(log, L, p[0], FLOOR, rule=on_nodes),
            propagate(log, L, p[0], -jnp.inf),
        )
        _, f, _, _ = winter.top(winter.BIRDS, K, p[0], data, p[4])
        S = winter.spread(winter.BIRDS, K, f, data, p[4])
        draws = np.asarray(
            winter.exact(
                winter.BIRDS, jax.random.key(SEED), f, S, data, p[4], keep=2000
            )
        )
        off = np.asarray(good["m"]) - draws.mean(0)
        out.append(
            dict(
                cruise=r["cruise"],
                kind=r["kind"],
                n=r["n"],
                highest=int(data.y.max()),
                size=r["size"],
                nodes_rounds=bad["rounds"],
                nodes_narrow=min(s[1] for s in bad["story"] if np.isfinite(s[1])),
                grid_narrow=float(min(s[1] for s in good["story"])),
                grid_rounds=good["rounds"],
                grid_moved=good["moved"],
                worst=float(abs(off).max()),
                laplace_worst=float(abs(np.asarray(f) - draws.mean(0)).max()),
            )
        )
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    water, arrays = ships()
    print(json.dumps(water, indent=1), flush=True)
    (HERE / "fits/others.json").write_text(
        json.dumps(dict(ships=water, surveys=surveys()), indent=1)
    )
    np.savez_compressed(
        HERE / "fits/others.npz", **{k: np.asarray(v) for k, v in arrays.items()}
    )
