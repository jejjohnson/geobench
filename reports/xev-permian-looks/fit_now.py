"""The forecasts of tutorial 20.5: is a source on now, from its looks so far?

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_now
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from chain import CONFIG as CHAIN
from chain import (
    by_kind,
    filtered,
    fitted,
    forecasts,
    log_shares,
    sources_of,
    spread,
    told,
)
from looks import CONFIG as LOOKS
from looks import ENDS, HERE, Panel, all_looks, panel, parts

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def logistic(X, y):
    """The weights of a logistic regression, by Newton steps."""
    o = CONFIG["logistic"]
    b = np.zeros(X.shape[1])
    for _ in range(o["steps"]):
        p = 1 / (1 + np.exp(-X @ b))
        curve = X.T @ (X * (p * (1 - p))[:, None]) + o["ridge"] * np.eye(len(b))
        b = b + np.linalg.solve(curve, X.T @ (y - p) - o["ridge"] * b)
    return b


def rivals(looks, train):
    """Forecasts of every look by simpler rules, whose numbers come from `train` alone."""
    seen, real = looks.seen.astype(float), looks.real
    so_far = np.cumsum(seen, 1) - seen
    n = np.arange(seen.shape[1])[None] * np.ones_like(seen)
    after = real & (so_far > 0)
    use = after & train[:, None]
    usual = seen[use].mean()
    last = np.c_[np.zeros(len(seen)), seen[:, :-1]]
    gap = np.c_[np.zeros(len(seen)), np.diff(looks.days, axis=1)]
    shares = {m: (so_far + m * usual) / (n + m) for m in CONFIG["weights"]}
    best = min(shares, key=lambda m: ((shares[m] - seen)[use] ** 2).mean())
    age = np.log1p(np.maximum(gap, 0) * 24)
    X = np.stack(
        [np.ones_like(seen), last, last * age, age, shares[best], looks.log_wind], -1
    )
    b = logistic(X[use], seen[use])
    return {
        "usual": np.full(seen.shape, usual),
        "last": np.where(
            last > 0, seen[use & (last > 0)].mean(), seen[use & (last == 0)].mean()
        ),
        "share": shares[best],
        "logistic": 1 / (1 + np.exp(-X @ b)),
    }


def empty_looks(q):
    """The chance that a source is on, after a sighting and then looks that see nothing.

    For each wind: a source that is new, and one that was seen at each of so many looks.
    """
    n = CONFIG["empties"]
    out = {}
    for name, before in (("once", 1), ("often", n)):
        for wind in CONFIG["winds"]:
            K = before + n + 1
            days = np.arange(K) * CONFIG["hours_between"] / 24
            seen = np.arange(K) < before
            looks = Panel(
                days[None],
                seen[None],
                np.full((1, K), np.nan),
                np.full((1, K), np.log(wind / LOOKS["reference_wind"])),
                np.ones((1, K), bool),
            )
            _, on, _ = forecasts(q, looks)
            # just after a look: the next one comes in an hour, so it's nearly the same
            out[f"{name} {wind:g}"] = np.asarray(on)[0, before:].round(4).tolist()
    return out


def followed(q, looks, table, chosen):
    """The chance that a source is on, all the time, from the looks up to then."""
    given = told(q, looks)
    chains = sources_of(q)
    out = []
    for i in chosen:
        n = int(looks.real[i].sum())

        def kind(source, i=i):
            _, after = filtered(source, given.days[i], given.given[i], given.real[i])
            return after

        after = jax.vmap(kind)(chains)
        _, _, of_kind = forecasts(q, jax.tree.map(lambda a, i=i: a[i : i + 1], looks))
        # the chance of each kind after look k is the one before look k + 1
        whole, _ = by_kind(q, jax.tree.map(lambda a, i=i: a[i : i + 1], given))
        last = jax.nn.softmax(log_shares(q) + whole[:, 0])
        weight = jnp.concatenate([of_kind[0, 1:n], last[None]])
        curve = []
        for k in range(n):
            until = (
                looks.days[i, k + 1]
                if k + 1 < n
                else looks.days[i, k] + CONFIG["after"]
            )
            times = np.linspace(looks.days[i, k], until, CONFIG["points"])
            lag = jnp.asarray(times - looks.days[i, k])
            on = jax.vmap(lambda s, p: s.prob_on_after(p, lag))(chains, after[:, k])
            curve.append(np.c_[times, np.asarray(weight[k] @ on)])
        mine = table[table.source == i]
        out.append(
            dict(
                source=int(i),
                days=mine.days.round(4).tolist(),
                seen=mine.seen.astype(int).tolist(),
                wind=mine.wind.round(1).tolist(),
                curve=np.concatenate(curve).round(4).tolist(),
                duty=np.asarray(weight @ jax.nn.sigmoid(q["duty"])).round(3).tolist(),
            )
        )
    return out


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    looks, part = panel(table), parts(table)
    said = {
        k: np.empty(looks.seen.shape)
        for k in ("usual", "share", "last", "logistic", "one", "two", "many")
    }
    for p in range(part.max() + 1):
        held, train = part == p, part != p
        for name, kinds in (("one", 1), ("two", CHAIN["kinds"])):
            q, _ = fitted(looks, kinds, use=train)
            said[name][held] = np.asarray(forecasts(q, looks)[0])[held]
        many = spread(q, looks, train)
        said["many"][held] = np.asarray(forecasts(many, looks)[0])[held]
        for name, of in rivals(looks, train).items():
            said[name][held] = of[held]
    so_far = np.cumsum(looks.seen, 1) - looks.seen
    after = looks.real & (so_far > 0)
    where, seen = np.nonzero(after)[0], looks.seen[after].astype(float)
    S = len(part)
    again = rng.integers(0, S, (CONFIG["redrawn"], S))
    number = np.bincount(where, minlength=S)
    drawn = number[again].sum(1)
    square, log, scores = {}, {}, {}
    for name, of in said.items():
        f = of[after]
        square[name] = np.bincount(where, (f - seen) ** 2, S)
        log[name] = np.bincount(where, np.log(np.where(seen > 0, f, 1 - f)), S)
        by_part = [
            square[name][part == p].sum() / number[part == p].sum()
            for p in range(part.max() + 1)
        ]
        scores[name] = dict(
            square=float(square[name].sum() / len(seen)),
            log=float(log[name].sum() / len(seen)),
            parts=by_part,
        )
    for name in said:
        less = 1 - square["many"][again].sum(1) / square[name][again].sum(1)
        nats = (log["many"] - log[name])[again].sum(1) / drawn
        scores[name] |= dict(
            less=[
                1 - scores["many"]["square"] / scores[name]["square"],
                *np.quantile(less, ENDS),
            ],
            nats=[
                scores["many"]["log"] - scores[name]["log"],
                *np.quantile(nats, ENDS),
            ],
        )
    f = said["many"][after]
    order = np.array_split(np.argsort(f), CONFIG["bins"])
    honest = [[float(f[b].mean()), float(seen[b].mean()), len(b)] for b in order]

    # the last flight: whom to visit first, from every look before it
    last = table.when >= pd.Timestamp(CONFIG["last_day"])
    before = table[~last]
    known = before[before.groupby("source").seen.transform("any")].copy()
    ids = np.sort(known.source.unique())
    known["source"] = np.searchsorted(ids, known.source)
    earlier = panel(known)
    q = spread(fitted(earlier, CHAIN["kinds"])[0], earlier)
    first = table[last].groupby("source").first()
    first = first[first.index.isin(ids)]
    asked = np.searchsorted(ids, first.index)
    # one more look for each of them, on the last day, whose result nobody uses
    more = first.reset_index().assign(source=asked)
    both = pd.concat([known, more]).sort_values(["source", "when"], ignore_index=True)
    new = both.when >= pd.Timestamp(CONFIG["last_day"])
    both.loc[new, ["seen"]] = False
    both.loc[new, ["rate"]] = np.nan
    both.loc[new, ["wind"]] = LOOKS["reference_wind"]  # nobody knows it the day before
    asking = panel(both)
    place = asking.real.sum(1)[asked] - 1
    simple = known.groupby("source").seen
    rank = {
        "many": np.asarray(forecasts(q, asking)[0])[asked, place],
        "share": simple.mean().to_numpy()[asked],
        # the last look first, and the share so far where that is equal
        "last": np.where(simple.last(), 1.0, 0.0)[asked] * 2
        + simple.mean().to_numpy()[asked],
    }
    hits = {
        name: [
            int(first.seen.to_numpy()[np.argsort(-of, kind="stable")[:n]].sum())
            for n in CONFIG["visits"]
        ]
        for name, of in rank.items()
    }
    whole = spread(fitted(looks, CHAIN["kinds"])[0], looks)
    n_looks = looks.real.sum(1)
    many = np.nonzero(n_looks >= np.quantile(n_looks, CONFIG["looked_at"]))[0]
    shares = looks.seen.sum(1)[many] / n_looks[many]
    pick = many[[int(np.abs(shares - s).argmin()) for s in CONFIG["examples"]]]
    fit = dict(
        looks=int(after.sum()),
        seen=float(seen.mean()),
        sources=S,
        scores=scores,
        honest=honest,
        last=dict(
            sources=len(first),
            seen=int(first.seen.sum()),
            hits=hits,
            visits=CONFIG["visits"],
        ),
        empties=empty_looks(whole),
        shown=followed(whole, looks, table, pick),
    )
    (HERE / "fits/now.json").write_text(json.dumps(fit))
    for k, v in fit.items():
        if k != "shown":
            print(k, v)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
