"""Forty moments between 5 and 9 June 2023: does expectation propagation settle, and how close is it?

pixi run dvc repro reports/gp-smoke-day/dvc.yaml:hours
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    SEED,
    START,
    climb,
    exact,
    full,
    moments,
    named,
    prior,
    reports,
    sweep,
    top,
    yes_no,
)

from geobench.tutorials.runs import effective_draws, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RATES = CONFIG["rates"]
MOST = CONFIG["most"]
FEW = CONFIG["few"]  # stations below 3 miles


def rounds(L, p, data, f):
    """How many rounds each rule needs, or 0 if it isn't there after `MOST`."""
    out = {}
    for rate in RATES:
        *_, m, _, _, k, _ = moments(L, p, data, rate, most=MOST, tol=1e-6)
        out[f"together_{rate}"] = int(k) if float(abs(m - f).max()) < 1e-3 else 0
    n = len(f)
    m, S, nat, lam = p[0] * jnp.ones(n), L @ L.T, jnp.zeros(n), jnp.zeros(n)
    for k in range(MOST):
        m, S, nat, lam, moved = sweep(m, S, nat, lam, p, data)
        if not moved > 1e-6:
            break
    out["one_by_one"] = k + 1 if float(abs(m - f).max()) < 1e-3 else 0
    return out


def one(hour, kind):
    r = reports(hour)
    p, value = climb(full(r), "ep")
    data = full(r)
    if (
        kind == "yes_no"
    ):  # these can't tell the unit of f, so sigma is that of the full reports
        data = yes_no(r)
        p, value = climb(data, "ep", start=np.asarray(p), free=(0, 1, 2))
    data = jax.tree.map(jnp.asarray, data)
    q, other = climb(
        data,
        "laplace",
        start=np.asarray(p),
        free=(0, 1, 2) if kind == "yes_no" else (0, 1, 2, 3),
    )
    L = jnp.linalg.cholesky(prior(p, data.where))
    nat, lam, m, S, mine, *_ = moments(L, p, data)
    f, C, summit, steps, _ = top(L, p, data)
    # what EP says about the settings that Laplace likes best
    there = moments(jnp.linalg.cholesky(prior(q, data.where)), q, data, 0.5, most=2000)
    draws = np.asarray(
        exact(jax.random.key(SEED), p, m, S, nat, lam, data, keep=2000)[0]
    )
    mean, sd = draws.mean(0), draws.std(0)
    against = {}
    for name, middle, cov in (("laplace", f, C), ("ep", m, S)):
        off, ratio = np.asarray(middle) - mean, np.sqrt(np.asarray(jnp.diag(cov))) / sd
        against[name] = dict(
            rms=float(np.sqrt((off**2).mean())),
            worst=float(abs(off).max()),
            sd=float(ratio.mean()),
            sd_low=float(ratio.min()),
            sd_high=float(ratio.max()),
        )
    return dict(
        hour=hour,
        kind=kind,
        n=len(r.miles),
        open=int(np.isinf(r.high).sum()),
        low=int((r.miles < 3).sum()),
        evidence=value,
        laplace_at_ep=float(summit),
        laplace_own=other,
        ep_at_laplace=float(there[4]),
        ep_at_laplace_moved=float(there[6]),
        own=named(q),
        fresh=min(effective_draws(draws[:, k]) for k in range(0, len(mean), 40)),
        p=np.asarray(p).tolist(),
        p_laplace=np.asarray(q).tolist(),
        **named(p),
        steps=int(steps),
        rounds=rounds(L, p, data, m),
        least=float(lam.min()),
        against=against,
    )


if __name__ == "__main__":
    # what every station told at each moment, for the figures
    told = {h: reports(float(h)) for h in range(3, 121, 3)}
    with np.load(HERE / "data/reports.npz") as file:
        name, lat, lon = file["name"], file["lat"], file["lon"]
    table = np.full((len(told), len(name)), np.nan)
    for row, r in zip(table, told.values(), strict=True):
        row[np.searchsorted(name, r.name)] = r.miles
    np.savez_compressed(
        HERE / "fits/told.npz", hour=np.array(list(told)), lat=lat, lon=lon, miles=table
    )
    low = {h: int((r.miles < 3).sum()) for h, r in told.items()}
    # yes or no needs some of both
    rows = run_jobs(
        one,
        [(float(h), "full") for h in low]
        + [(float(h), "yes_no") for h, k in low.items() if k >= FEW],
        tasks_per_process=8,
    )
    (HERE / "fits/hours.json").write_text(json.dumps(rows, indent=1))
    for kind in ("full", "yes_no"):
        mine = [r for r in rows if r["kind"] == kind]
        for rule in mine[0]["rounds"]:
            k = np.array([r["rounds"][rule] for r in mine])
            print(
                kind,
                rule,
                "fails",
                int((k == 0).sum()),
                "median",
                np.median(k[k > 0]),
                "most",
                k.max(),
            )
        gone = [r for r in mine if r["laplace_own"] - r["ep_at_laplace"] > 5]
        print(
            kind,
            "Laplace's own settings are nonsense in",
            len(gone),
            "of",
            len(mine),
            [
                (
                    r["hour"],
                    round(r["laplace_own"]),
                    round(r["ep_at_laplace"]),
                    r["own"],
                )
                for r in gone
            ],
        )
        for name in ("laplace", "ep"):
            print(
                kind,
                name,
                {
                    k: round(float(np.median([r["against"][name][k] for r in mine])), 4)
                    for k in mine[0]["against"][name]
                },
                "worst of all",
                max(r["against"][name]["worst"] for r in mine),
            )
