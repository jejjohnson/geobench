"""The numbers of tutorial 30.7: what a site gives off, learned where satellites have
looked, and carried to where they haven't. Each step is tested on regions left out, and the
last one adds up the world's oil and gas."""

import json

import numpy as np
import pandas as pd
from field import HERE
from scipy.optimize import least_squares

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]


def table(which):
    """The regions of one test: counts (region, kind), gas in Gg a year and its error as a
    spread of the logarithm."""
    c = CONFIG[which]
    d = pd.read_csv(HERE / "data/regions.csv")
    d = d[d.kind == c["regions"]]
    d = d[d.tropomi.notna() & ~d.name.isin(c["without"])].reset_index(drop=True)
    off = np.log(d.tropomi_high / d.tropomi_low) / (2 * 1.96)
    return d, d[list(c["guess"])].to_numpy(float), d.tropomi.to_numpy(), off.to_numpy()


def learn(n, gas, off, guess, loose, spread):
    """Gas a year of one of each kind: the middle, and the covariance of its logarithm.
    `gas = n @ m`, each region off by a factor of its own. Each `m` is believed to lie
    around a guess, within a wide factor."""
    first = np.log(guess)
    weight = 1 / np.hypot(off, spread)

    def miss(x):
        return np.r_[
            (np.log(gas) - np.log(n @ np.exp(x))) * weight, (x - first) / loose
        ]

    got = least_squares(miss, first)
    return got.x, np.linalg.inv(got.jac.T @ got.jac)


def evidence(n, gas, off, guess, loose):
    """How well each spread between regions explains them: the weight of each (Laplace's
    rule around the best fit)."""
    out = []
    for s in CONFIG["spreads"]:
        x, cov = learn(n, gas, off, guess, loose, s)
        wide = np.hypot(off, s)
        r = (np.log(gas) - np.log(n @ np.exp(x))) / wide
        p = (x - np.log(guess)) / loose
        fit = (
            -0.5 * (r @ r + p @ p)
            - np.log(wide).sum()
            + 0.5 * np.linalg.slogdet(cov)[1]
        )
        out.append(fit)
    out = np.exp(np.array(out) - max(out))
    return out / out.sum()


def carry(n_new, n, gas, off, guess, loose, rng, draws):
    """Draws of the gas of new regions, each with a factor of its own."""
    weights = evidence(n, gas, off, guess, loose)
    picks = rng.choice(len(weights), draws, p=weights)
    out, kinds, spreads = [], [], []
    for k in np.unique(picks):
        m = (picks == k).sum()
        x, cov = learn(n, gas, off, guess, loose, CONFIG["spreads"][k])
        x = np.exp(rng.multivariate_normal(x, cov, m))
        own = np.exp(rng.normal(0, CONFIG["spreads"][k], (m, len(n_new))))
        out.append(x @ n_new.T * own)
        kinds.append(x)
        spreads += [CONFIG["spreads"][k]] * m
    return np.concatenate(out), np.concatenate(kinds), np.array(spreads)


def left_out(which, columns=None):
    """Each region told from the others: the range, and the typical factor it misses by."""
    c = CONFIG[which]
    d, _, gas, off = table(which)
    columns = list(columns or c["guess"])
    guess = np.array([(c["guess"] | c["rivals"])[k] for k in columns])
    n = d[columns].to_numpy(float)
    rng = np.random.default_rng(CONFIG["seed"])
    rows = []
    for k in range(len(d)):
        rest = np.arange(len(d)) != k
        told, *_ = carry(n[k : k + 1], n[rest], gas[rest], off[rest], guess, c["loose"], rng, CONFIG["draws"])  # fmt: skip
        rows.append(np.quantile(told[:, 0], SPAN).tolist())
    rows = np.array(rows)
    miss = np.log(gas / rows[:, 1])
    return dict(
        ranges=rows.tolist(), factor=float(np.exp(np.sqrt(np.mean(miss**2)))),
        typical=float(np.exp(np.median(np.abs(miss)))),
        held=int(((gas > rows[:, 0]) & (gas < rows[:, 2])).sum()), regions=len(d),
        sum=[float(gas.sum()), float(rows[:, 1].sum())],
    )  # fmt: skip


def study(which):
    """One set of regions: what each kind gives off, the spread, and the test."""
    c = CONFIG[which]
    d, n, gas, off = table(which)
    guess = np.array(list(c["guess"].values()))
    rng = np.random.default_rng(CONFIG["seed"])
    told, kinds, spreads = carry(
        n, n, gas, off, guess, c["loose"], rng, CONFIG["draws"]
    )
    share = (kinds[:, None] * n).sum(1)
    sets = {k: c["tests"][k] for k in c["tests"]}
    return dict(
        names=d.name.tolist(), gas=gas.tolist(), low=d.tropomi_low.tolist(), high=d.tropomi_high.tolist(),
        large=d.large.fillna(0).tolist(), n=n.tolist(), kinds=list(c["guess"]),
        each=np.quantile(kinds, SPAN, 0).T.tolist(),
        share=np.median(share / share.sum(1, keepdims=True), 0).tolist(),
        spread=np.quantile(spreads, SPAN).tolist(),
        tests={k: left_out(which, v) for k, v in sets.items()},
    )  # fmt: skip


def world():
    """Every country's oil and gas: the surveyed ones as seen, the others told from them."""
    c = CONFIG["countries"]
    d, n, gas, off = table("countries")
    made = pd.read_csv(HERE / "data/countries.csv")
    burnt = pd.read_csv(HERE / "data/flares.csv").set_index("country").burnt
    names = made.country.str.upper().replace(CONFIG["names"])
    missing = sorted(set(names) - set(burnt.index))
    made["burnt"] = names.map(burnt).fillna(0) / 1e3
    new = made[~made.iso_code.isin(d.iso)].reset_index(drop=True)
    guess = np.array(list(c["guess"].values()))
    rng = np.random.default_rng(CONFIG["seed"])
    kinds = list(c["guess"])
    told, each, spreads = carry(new[kinds].to_numpy(float), n, gas, off, guess, c["loose"], rng, CONFIG["draws"])  # fmt: skip
    seen = np.exp(rng.normal(np.log(gas), off, (len(told), len(gas))))
    rest = new.iso_code.to_numpy() != "USA"
    firm = (
        each @ new.loc[rest, kinds].to_numpy(float).T
    )  # the same without a factor of their own
    pooled = gas.sum() / n[:, :2].sum() * new.loc[rest, ["gas", "oil"]].to_numpy().sum()
    ten = table("basins")
    # the ten basins as seen, in place of what the United States are told to give off
    checked = np.exp(rng.normal(np.log(ten[2]), ten[3], (len(told), len(ten[2])))).sum(
        1
    )
    # and what the country makes outside of them, told from the other countries
    usa = new.loc[~rest, kinds].to_numpy(float)[0] - ten[0][kinds].sum().to_numpy(float)
    outside = each @ np.maximum(usa, 0) * np.exp(rng.normal(0, spreads))
    total = seen.sum(1) + told[:, rest].sum(1) + checked + outside
    top = np.flatnonzero(rest)[
        np.argsort(-np.median(told[:, rest], 0))[: CONFIG["top"]]
    ]
    return dict(
        missing=missing, seen=np.quantile(seen.sum(1), SPAN).tolist(), surveyed=len(d),
        new=np.quantile(told.sum(1), SPAN).tolist(), countries=len(new),
        firm=np.quantile(firm.sum(1), SPAN).tolist(),
        total=np.quantile(seen.sum(1) + told.sum(1), SPAN).tolist(),
        mean=float((seen.sum(1) + told.sum(1)).mean()),
        with_usa=np.quantile(total, SPAN).tolist(), with_usa_mean=float(total.mean()),
        others=np.quantile(told[:, rest].sum(1), SPAN).tolist(),
        usa=dict(
            basins=np.quantile(checked, SPAN).tolist(), outside=np.quantile(outside, SPAN).tolist(),
            told=np.quantile(told[:, ~rest], SPAN).tolist(), makes=np.maximum(usa, 0).tolist(),
        ),
        observed=np.quantile(seen.sum(1) + checked, SPAN).tolist(),
        pooled=float(pooled), spread=np.quantile(spreads, SPAN).tolist(),
        energy=[float(n[:, :2].sum()), float(new[["gas", "oil"]].to_numpy().sum())],
        top=[[new.country[i], *np.quantile(told[:, i], SPAN).tolist()] for i in top],
        density=np.histogram(np.log10(total / 1e3), 60, (1.2, 2.8))[0].tolist(),
    )  # fmt: skip


if __name__ == "__main__":
    numbers = {k: study(k) for k in ("basins", "countries")} | dict(world=world())
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/world.json").write_text(json.dumps(numbers))
