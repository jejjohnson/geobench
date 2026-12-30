"""Three weeks hidden in every summer, or all of September: five means, and rivals without a model.

The settings are fitted again without the hidden days. The heat and the wind of the hidden days are known.

    pixi run dvc repro reports/gp-ocean-warming/dvc.yaml:hide
"""

import json

import numpy as np
from model import (
    HERE,
    LONGER,
    MODELS,
    SUMMER,
    YEARS,
    fit,
    predict,
    record,
    seen_days,
    summers,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


GAPS = CONFIG["gaps"]  # days after 1 June


def scored(mu, V, weights, truth):
    """A mix of Gaussians, one for each h: error, score of each day and of all days at once."""
    mean, sd = (
        mu @ weights,
        np.sqrt(np.diag(V) + ((mu - (mu @ weights)[:, None]) ** 2) @ weights),
    )
    ok = np.isfinite(truth)
    z = truth[ok]
    one = (
        np.exp(-0.5 * (z[:, None] - mu[ok]) ** 2 / np.diag(V)[ok, None])
        / np.sqrt(2 * np.pi * np.diag(V)[ok, None])
        @ weights
    )
    L = np.linalg.cholesky(V[np.ix_(ok, ok)])
    q = (
        -0.5 * (np.linalg.solve(L, z[:, None] - mu[ok]) ** 2).sum(0)
        - np.log(np.diag(L)).sum()
        - 0.5 * ok.sum() * np.log(2 * np.pi)
    )
    together = float(np.log((np.exp(q - q.max()) * weights).sum()) + q.max())
    return (
        mean,
        sd,
        dict(
            error=(z - mean[ok]).tolist(),
            inside=(np.abs(z - mean[ok]) < 1.96 * sd[ok]).tolist(),
            nats=np.log(one).tolist(),
            together=together,
        ),
    )


def rivals(d, seen, s, days):
    """A line between the days on both sides (or the last day again), and the same for the difference to other summers."""
    t, y, ok = d["t"], d["y"][s], seen[s]
    others = np.nanmean(np.delete(d["y"], s, axis=0), axis=0)
    line = np.interp(t[days], t[ok], y[ok])
    return {
        "nearest days": line,
        "other summers": others[days] + np.interp(t[days], t[ok], (y - others)[ok]),
    }


def score(d, hidden):
    """Every mean on one choice of hidden days."""
    seen, days, out = seen_days(d, hidden), np.flatnonzero(hidden), {}
    for name in MODELS:
        theta, value = fit(d, seen, name)
        rows, curves = [], []
        for s in range(len(YEARS)):
            mean, sd, row = scored(
                *predict(theta, d, seen, name, s, days), d["y"][s][days]
            )
            rows.append(row)
            curves.append(dict(mean=mean.round(3).tolist(), sd=sd.round(3).tolist()))
        out[name] = dict(
            theta=np.exp(theta).tolist(), evidence=value, rows=rows, curves=curves
        )
    for s in range(len(YEARS)):
        for name, guess in rivals(d, seen, s, days).items():
            off = d["y"][s][days] - guess
            out.setdefault(name, dict(rows=[]))["rows"].append(
                dict(error=off[np.isfinite(off)].tolist())
            )
    return out


def summary(runs):
    """All hidden days of all runs, and the difference to the best model with its error over the summers."""
    out = {}
    for name in runs[0]:
        rows = [
            [r[name]["rows"][s] for r in runs] for s in range(len(YEARS))
        ]  # by summer
        errors = [np.concatenate([q["error"] for q in row]) for row in rows]
        out[name] = dict(
            rmse=float(np.sqrt(np.mean(np.concatenate(errors) ** 2))),
            mse=[float(np.mean(e**2)) for e in errors],
            bias=float(np.concatenate(errors).mean()),
        )
        if "nats" in rows[0][0]:
            pool = lambda k: np.concatenate([q[k] for row in rows for q in row])
            out[name] |= dict(
                inside=float(pool("inside").mean()),
                nats=float(pool("nats").mean()),
                together=[float(np.sum([q["together"] for q in row])) for row in rows],
                evidence=[r[name]["evidence"] for r in runs],
            )
    return out


if __name__ == "__main__":
    r = record()
    d, longer = summers(r), summers(r, LONGER)
    gaps = [score(d, (d["t"] >= a) & (d["t"] < b)) for a, b in GAPS]
    september = score(longer, longer["t"] >= SUMMER)
    out = dict(
        gaps=summary(gaps),
        september=summary([september]),
        curves={name: september[name]["curves"] for name in MODELS},
        settings={name: september[name]["theta"] for name in MODELS},
    )
    typical = lambda rows: float(np.nanmedian(longer["layer"][:, rows]))
    out["layer"] = dict(
        august=typical(slice(SUMMER - 31, SUMMER)),
        september=typical(slice(SUMMER, LONGER)),
    )  # m, on the wire
    (HERE / "fits/hidden.json").write_text(json.dumps(out, indent=1) + "\n")
    for part in ("gaps", "september"):
        for name, v in out[part].items():
            print(
                part,
                name,
                {
                    k: np.round(v[k], 3).tolist()
                    if k != "together"
                    else round(float(np.mean(v[k])), 2)
                    for k in v
                    if k != "mse"
                },
            )
