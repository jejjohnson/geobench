"""Which floats are wrong? Ten months, with the settings that January 2020 gave. The correction of the experts is the truth.

A float is *bad* if an expert took off more than 0.010 and *fine* if it was less than 0.003. Every way gives a float a
miss (sent minus expected) and a score, and the alarm is for the highest scores, because a drifting sensor reports too
much salt. What to compare was settled on January 2020, and the other nine months played no part in that.
"""

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from model import (
    FIT_MONTH,
    HERE,
    cached_variance,
    covariance,
    distance,
    keep,
    kernel,
    lanczos,
    load,
)
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEPS = CONFIG["steps"]  # of Lanczos
SUSPICIOUS = CONFIG[
    "suspicious"
]  # 0.001, off from the median of the twenty nearest floats
BAD, FINE, FALSE = CONFIG["bad"], CONFIG["fine"], CONFIG["false"]
BANDS = CONFIG["bands"]  # degrees north
DRAWS, SEED = CONFIG["draws"], CONFIG["seed"]


def per_float(index, values):
    return np.bincount(index, values) / np.bincount(index)


def rivals(data, index):
    """Two answers without a model: the mean of the five nearest floats, and the median of the twenty nearest."""
    where = np.stack([per_float(index, x) for x in data["where"].T], axis=1)
    sent = per_float(index, data["y"])
    apart = distance(where, where)
    np.fill_diagonal(apart, np.inf)
    order = np.argsort(apart, axis=1)
    return {
        "five nearest": sent - sent[order[:, :5]].mean(1),
        "median of twenty": sent - np.median(sent[order[:, :20]], axis=1),
    }


def without_floats(inverse, v, index, own):
    """Miss and standard deviation for every float, from the block of A⁻¹ that belongs to its readings.

    C = ([A⁻¹]_SS)⁻¹ is the covariance of the readings without the float. For a float that is fine, the part
    `own²` of its own offset does not belong in there.
    """
    miss, spread = np.zeros(index.max() + 1), np.zeros(index.max() + 1)
    for i in range(len(miss)):
        S = np.flatnonzero(index == i)
        C = np.linalg.inv(inverse[np.ix_(S, S)])
        miss[i], spread[i] = (C @ v[S]).mean(), C.mean() - own**2
    return miss, spread


def ways(data, settings, plain):
    """The miss and the score of every float, by every way."""
    names, index = np.unique(data["name"], return_inverse=True)
    out = {way: (miss, miss) for way, miss in rivals(data, index).items()}
    y, own, noise = data["y"], settings["own"], settings["noise"]

    A = covariance(data, plain)
    factor = cho_factor(A, lower=True)
    miss, var = without_floats(
        cho_solve(factor, np.eye(len(y))), cho_solve(factor, y), index, 0.0
    )
    out["no offset, without the float"] = miss, miss / np.sqrt(var)

    A = covariance(data, settings)
    factor = cho_factor(A, lower=True)
    inverse, v = cho_solve(factor, np.eye(len(y))), cho_solve(factor, y)
    K = kernel(data["where"], data["where"], settings)
    miss, var = y - K @ v, settings["size"] ** 2 - np.einsum("ij,ij->j", K, inverse @ K)
    out["all readings"] = (
        per_float(index, miss),
        per_float(index, miss / np.sqrt(var + noise**2)),
    )
    alone = np.diag(inverse)
    out["without the reading"] = (
        per_float(index, v / alone),
        per_float(index, v / np.sqrt(alone)),
    )
    miss, var = without_floats(inverse, v, index, own)
    out["without the float"] = miss, miss / np.sqrt(var)

    # take out the suspicious floats, and check every float against the others that are left
    suspicious = abs(out["median of twenty"][0]) > SUSPICIOUS
    rest = keep(data, ~suspicious[index])
    A = covariance(rest, settings)
    factor = cho_factor(A, lower=True)
    left = np.unique(index[~suspicious[index]], return_inverse=True)[1]
    miss, exact = np.zeros(len(names)), np.zeros(len(names))
    miss[~suspicious], exact[~suspicious] = without_floats(
        cho_solve(factor, np.eye(len(A))), cho_solve(factor, rest["y"]), left, own
    )
    # a suspicious float is now like a new one: a best guess and an error bar at its places
    v, (Q, T) = cho_solve(factor, rest["y"]), lanczos(A, rest["y"], STEPS)
    cached = exact.copy()
    for i in np.flatnonzero(suspicious):
        S = np.flatnonzero(index == i)
        cross = kernel(rest["where"], data["where"][S], settings)
        before = kernel(
            data["where"][S], data["where"][S], settings
        ).mean() + noise**2 / len(S)
        miss[i] = (data["sent"][S] - rest["mean"] - cross.T @ v).mean()
        middle = cross.mean(1)
        exact[i] = before - middle @ cho_solve(factor, middle)
        inside = Q.T @ middle
        cached[i] = before - inside @ np.linalg.solve(T, inside)
    out["without suspicious floats"] = miss, miss / np.sqrt(exact)
    out["the same, cached"] = miss, miss / np.sqrt(cached)
    return (
        names,
        index,
        out,
        dict(
            suspicious=suspicious, spread=np.sqrt(exact), spread_cached=np.sqrt(cached)
        ),
    )


def truth(data, index):
    """The mean correction of every float, and whether an expert has looked at it, or thrown it away."""
    expert = per_float(index, data["expert"]) == 1
    drift = per_float(index, data["sent"] - data["judged"])
    return np.where(expert, drift, np.nan), expert & (
        per_float(index, data["useless"]) == 1
    )


def one(month):
    fits = json.loads((HERE / "fits/settings.json").read_text())
    data = load(month)
    names, index, out, more = ways(
        data, fits["offset"]["settings"], fits["plain"]["settings"]
    )
    drift, useless = truth(data, index)
    table = dict(
        month=month,
        name=names,
        readings=np.bincount(index),
        lat=per_float(index, data["lat"]),
        lon=per_float(index, data["lon"]),
    )
    table |= (
        dict(sent=per_float(index, data["sent"]), drift=drift, useless=useless) | more
    )
    for way, (miss, value) in out.items():
        table |= {f"{way} | miss": miss, f"{way} | score": value}
    return pd.DataFrame(table)


def summary(table):
    """For every way: the bad floats found when 5 % of the fine ones raise an alarm, and how far off the drift is."""
    drift, useless = table["drift"].round(2), table["useless"]
    bad, fine = drift > BAD, drift.abs() < FINE
    out = dict(
        floats=len(table),
        judged=int(drift.notna().sum()),
        bad=int(bad.sum()),
        fine=int(fine.sum()),
        useless=int(useless.sum()),
        suspicious=int(table["suspicious"].sum()),
        drift=drift[bad].median(),
    )
    out["cached_ratio"] = (table["spread_cached"] / table["spread"])[
        table["suspicious"]
    ].median()
    for way in [c.split(" | ")[0] for c in table if c.endswith("| miss")]:
        miss, value = table[f"{way} | miss"], table[f"{way} | score"]
        bar = value[fine].quantile(1 - FALSE)
        out[way] = dict(
            bar=bar, found=(value[bad] > bar).mean(), found_useless=(value[useless] > bar).mean(),
            found_by_miss=(miss[bad] > miss[fine].quantile(1 - FALSE)).mean(),
            error=(miss - drift)[bad].abs().median(), error_fine=(miss - drift)[fine].abs().median(),
            miss=miss[bad].median(), bias=miss[fine].mean(), spread=np.sqrt((value[fine] ** 2).mean()),
        )  # fmt: skip
    return out


def resampled(table, way, rival):
    """The gain of `way` over `rival`, in bad floats found and in the error of the drift, with floats drawn again.

    A float is in several months, so whole floats are drawn, with all of their months.
    """
    rng = np.random.default_rng(SEED)
    drift = table["drift"].round(2).to_numpy()
    bad, fine = drift > BAD, np.abs(drift) < FINE
    month, name = (
        np.unique(table[c], return_inverse=True)[1] for c in ("month", "name")
    )
    values = {
        w: (
            table[f"{w} | score"].to_numpy(),
            np.abs(table[f"{w} | miss"].to_numpy() - drift),
        )
        for w in (way, rival)
    }
    rows = np.argsort(name, kind="stable")
    starts = np.searchsorted(name[rows], np.arange(name.max() + 2))
    gains = []
    for _ in range(DRAWS):
        drawn = rng.integers(name.max() + 1, size=name.max() + 1)
        pick = np.concatenate([rows[starts[i] : starts[i + 1]] for i in drawn])
        gain = []
        for m in range(month.max() + 1):
            here = pick[month[pick] == m]
            b, f = here[bad[here]], here[fine[here]]
            (found, error), (found_rival, error_rival) = (
                ((s[b] > np.quantile(s[f], 1 - FALSE)).mean(), np.median(e[b]))
                for s, e in values.values()
            )
            gain.append((found - found_rival, error - error_rival))
        gains.append(np.mean(gain, axis=0))
    return dict(zip(("found_se", "error_se"), np.std(gains, axis=0), strict=True))


def everything(table):
    """January 2020, every other month, their mean, and what the bars of January do there."""
    months = {str(m): summary(t) for m, t in table.groupby("month")}
    january = months[str(FIT_MONTH)]
    out = dict(months=months, test={}, against={})
    others = [m for m in months if m != str(FIT_MONTH)]
    ways = [k for k, v in january.items() if isinstance(v, dict)]
    drift = table["drift"].round(2)
    for way in ways:
        values = pd.DataFrame([months[m][way] for m in others])
        out["test"][way] = {k: values[k].mean() for k in values} | {
            f"{k}_se": values[k].std() / np.sqrt(len(values))
            for k in ("found", "error")
        }
        test = table["month"] != FIT_MONTH
        alarm = table[f"{way} | score"] > january[way]["bar"]
        out["test"][way] |= dict(
            january_found=alarm[test & (drift > BAD)].mean(),
            january_false=alarm[test & (drift.abs() < FINE)].mean(),
        )
        rival = pd.DataFrame([months[m]["median of twenty"] for m in others])
        for k in ("found", "error"):
            gap = values[k] - rival[k]
            out["against"].setdefault(way, {})[k] = dict(
                mean=gap.mean(),
                se=gap.std() / np.sqrt(len(gap)),
                higher=int((gap > 0).sum()),
            )
    best, test = "without suspicious floats", table[table["month"] != FIT_MONTH]
    out["resampled"] = resampled(test, best, "median of twenty")
    # are the error bars of the fine floats right everywhere?
    fine = test[test["drift"].round(2).abs() < FINE]
    out["bands"] = {
        f"{a} to {b}": dict(
            floats=len(t), spread=np.sqrt((t[f"{best} | score"] ** 2).mean())
        )
        for a, b in zip(BANDS, BANDS[1:], strict=False)
        for t in [fine[fine["lat"].between(a, b, inclusive="left")]]
    }
    return out


if __name__ == "__main__":
    with np.load(HERE / "data/argo.npz") as file:
        months = [int(m) for m in np.unique(file["month"])]
    with Pool(2) as pool:  # a gigabyte each
        table = pd.concat(pool.map(one, months, chunksize=1))
    table.to_csv(HERE / "fits/floats.csv", index=False, float_format="%.4f")
    (HERE / "fits/months.json").write_text(
        json.dumps(everything(table), indent=1, default=float)
    )
