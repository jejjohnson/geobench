"""An intensity of fires driven by what the land is like, for tutorial 21.2.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_covariates
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from fires import (
    CONFIG as SHARED,
    HERE,
    SIDE,
    Land,
    features,
    fit_rate,
    gain,
    ranged,
    squares,
)
from fit_randomness import Null, Pairs, R, lifted
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
NAMES = SHARED["features"]


def with_level(X, bends=False):
    """A constant in front of the columns, and their squares after them."""
    return np.column_stack([np.ones(len(X)), X, *([X**2] if bends else [])])


def by_chain(X, counts, area, key):
    """The same posterior with NUTS, for the cells' counts."""
    prior = SHARED["prior"]

    def model():
        level = numpyro.sample("level", dist.Normal(prior["middle"], prior["level"]))
        slope = numpyro.sample(
            "slope", dist.Normal(0, prior["slope"]).expand([X.shape[1] - 1])
        )
        eta = level + jnp.asarray(X[:, 1:]) @ slope
        numpyro.factor("fires", counts @ eta - area @ jnp.exp(eta))

    c = CONFIG["chain"]
    chain = MCMC(
        NUTS(model, target_accept_prob=c["target"]),
        num_warmup=c["warmup"],
        num_samples=c["samples"],
        num_chains=c["chains"],
        chain_method="sequential",
        progress_bar=False,
    )
    chain.run(key)
    kept = summary(chain.get_samples(group_by_chain=True))
    return dict(
        mean=rounded(np.r_[kept["level"]["mean"], kept["slope"]["mean"]], 4),
        sd=rounded(np.r_[kept["level"]["std"], kept["slope"]["std"]], 5),
        worst=float(max(np.max(v["r_hat"]) for v in kept.values())),
        diverged=int(chain.get_extra_fields()["diverging"].sum()),
    )


if __name__ == "__main__":
    land, rng = Land(), np.random.default_rng(CONFIG["seed"])
    Z, spread = features(land.table, land)
    area = land.area
    years = land.fires.year.to_numpy()
    each = {y: land.counts(land.fires[years == y]) for y in np.unique(years)}
    learn = [y for y in each if CONFIG["train"][0] <= y <= CONFIG["train"][1]]
    hide = [y for y in each if CONFIG["test"][0] <= y <= CONFIG["test"][1]]
    train, test = sum(each[y] for y in learn), sum(each[y] for y in hide)
    print(int(train.sum()), "fires to learn from,", int(test.sum()), "hidden")

    X = with_level(Z)
    exposure = area * len(learn)
    beta, cov = fit_rate(X, train, exposure)
    print(
        dict(zip(["level", *NAMES], beta.round(3), strict=True)),
        np.sqrt(np.diag(cov)).round(4),
    )

    def by_model(columns, bends=False):
        """The function from the counts of the cells that were seen to a rate in all, for some of the features."""
        x = with_level(Z[:, columns], bends)

        return lambda counts, keep: np.exp(
            x @ fit_rate(x[keep], counts[keep], area[keep])[0]
        )

    def by_map(km):
        return lambda counts, keep: land.filled(counts, km, keep)

    everything = list(range(len(NAMES)))
    models = {name: by_model([k]) for k, name in enumerate(NAMES)}
    models |= {
        f"no {name}": by_model([k for k in everything if k != j])
        for j, name in enumerate(NAMES)
    }
    models |= dict(all=by_model(everything), bends=by_model(everything, True))
    models |= {f"map {km:g}": by_map(km) for km in CONFIG["widths"]}

    # hidden summers at known places; and hidden squares, where no fire was ever seen
    square = squares(land.middle, CONFIG["block"])
    folds = {}
    for side in CONFIG["hidden"]:
        its = squares(land.middle, side)
        folds[side] = (
            rng.permutation(its.max() + 1) % min(CONFIG["folds"], its.max() + 1)
        )[its]
    whole = np.ones(len(area), bool)

    def nats(rate):
        """The gain over an even map in each cell; the rate is made a density first, so its total earns nothing."""
        return np.log(rate / (rate * area).sum() * area.sum())

    logs = {}
    for name, model in models.items():
        logs[name] = dict(summers=nats(model(train, whole)))
        for side, fold in folds.items():
            hidden = np.zeros(len(area))
            for f in range(fold.max() + 1):
                hidden[fold == f] = model(train, fold != f)[fold == f]
            logs[name][f"squares {side:g}"] = nats(hidden)
    by_square = np.array(
        [np.bincount(square, test * v) for m in logs.values() for v in m.values()]
    )
    fires = np.bincount(square, test)
    redrawn = [
        rng.integers(0, len(fires), len(fires)) for _ in range(CONFIG["redraws"])
    ]
    ends = [CONFIG["quantiles"][0], CONFIG["quantiles"][-1]]
    keys = [(m, w) for m in logs for w in logs[m]]
    scores = {m: {} for m in logs}
    for i, (m, w) in enumerate(keys):
        scores[m][w] = ranged(by_square[i], fires, redrawn, ends)
        print(m, w, scores[m][w])
    place = {k: i for i, k in enumerate(keys)}
    lead = {}
    for w in logs["all"]:
        best = max(
            (f"map {km:g}" for km in CONFIG["widths"]),
            key=lambda m, w=w: scores[m][w][0],
        )
        gap = by_square[place["all", w]] - by_square[place[best, w]]
        lead[w] = dict(map=best, all_over_map=ranged(gap, fires, redrawn, ends))
    print(lead)

    # how sure are the slopes? The fit, a chain, whole squares and whole summers again
    chain = by_chain(X, train, exposure, jax.random.key(CONFIG["seed"]))
    print(chain)
    members = [np.flatnonzero(square == s) for s in range(square.max() + 1)]
    squares_again, summers_again = [], []
    for i in redrawn:
        rows = np.concatenate([members[s] for s in i])
        squares_again.append(fit_rate(X[rows], train[rows], exposure[rows])[0])
        summers_again.append(
            fit_rate(X, sum(each[y] for y in rng.choice(learn, len(learn))), exposure)[
                0
            ]
        )
    sd = dict(
        fit=np.sqrt(np.diag(cov)),
        squares=np.std(squares_again, 0, ddof=1),
        summers=np.std(summers_again, 0, ddof=1),
    )
    print({k: v.round(4) for k, v in sd.items()})

    # from the lowest to the highest tenth of the land, how many times more fires?
    order = [np.argsort(Z[:, k]) for k in everything]
    share = [np.cumsum(area[o]) / area.sum() for o in order]
    low, high = (
        np.array(
            [
                Z[o[np.searchsorted(s, q)], k]
                for k, (o, s) in enumerate(zip(order, share, strict=True))
            ]
        )
        for q in CONFIG["ends"]
    )
    times = {}
    for k, name in enumerate(NAMES):
        draws = np.exp(np.array(squares_again)[:, k + 1] * (high[k] - low[k]))
        alone = fit_rate(X[:, [0, k + 1]], train, exposure)[0][1]
        times[name] = dict(
            times=rounded(
                [np.exp(beta[k + 1] * (high[k] - low[k])), *np.quantile(draws, ends)], 3
            ),
            alone=float(np.exp(alone * (high[k] - low[k]))),
        )
    print(times)

    # one feature at a time: the fires in bins with the same land, and what the fit expects there
    expected = exposure * np.exp(X @ beta)
    ways = land.table.assign(people=land.table.people / area, steep=land.table.rough)
    bins = {}
    for k, name in enumerate(NAMES):
        which = np.empty(len(area), int)
        which[order[k]] = np.minimum(
            (share[k] * CONFIG["bins"]).astype(int), CONFIG["bins"] - 1
        )
        total = lambda v, which=which: np.bincount(which, v, CONFIG["bins"])
        per = 100 / total(exposure)
        bins[name] = dict(
            at=rounded(total(ways[name] * area) / total(area), 3),
            seen=rounded(total(train) * per, 3),
            fitted=rounded(total(expected) * per, 3),
        )

    # do the counts of larger boxes spread as a Poisson law says?
    box = squares(land.middle, CONFIG["boxes"])
    rate = np.exp(X @ beta)
    scale = (
        test.sum() / (rate * area).sum()
    )  # the number of the hidden summers, so only the map is on trial
    model, seen = np.bincount(box, rate * area * scale), np.bincount(box, test)
    big = model >= CONFIG["least"]
    draws = rng.poisson(model[big], (CONFIG["redraws"], big.sum()))
    lo, hi = np.quantile(draws, ends, axis=0)
    boxes = dict(
        many=int(big.sum()),
        inside=int(((seen[big] >= lo) & (seen[big] <= hi)).sum()),
        chance=float(((draws >= lo) & (draws <= hi)).mean()),
        spread=float(np.mean((seen[big] - model[big]) ** 2 / model[big])),
        x=rounded(
            np.bincount(box, land.middle[:, 0] * area) / np.bincount(box, area), 1
        ),
        y=rounded(
            np.bincount(box, land.middle[:, 1] * area) / np.bincount(box, area), 1
        ),
        seen=seen.astype(int).tolist(),
        model=rounded(model, 2),
    )
    print(
        {k: v for k, v in boxes.items() if k in ("many", "inside", "chance", "spread")}
    )

    # larger cells
    coarse = {}
    for km in CONFIG["coarse"]:
        g = squares(land.middle, km)
        a = np.bincount(g, area)
        table = land.table.assign(people=land.table.people)
        joined = {
            c: np.bincount(g, table[c] * area) / a
            for c in ("height", "rough", "trees", "crops")
        }
        joined["people"] = np.bincount(g, table.people)
        wide = land.table.iloc[: len(a)].assign(**joined)
        block = type("Block", (), dict(area=a))
        z, s = features(wide, block)
        b = fit_rate(with_level(z), np.bincount(g, train), a * len(learn))[0]
        coarse[km] = rounded(
            b[1:] / s, 4
        )  # for one unit of the feature, not of its spread
    print("slopes a unit", rounded(beta[1:] / spread, 4), coarse)

    # K once more, with the land in the null
    n = int(each[CONFIG["year"]].sum())
    pairs = Pairs(land)
    where = land.fires.loc[years == CONFIG["year"], ["x", "y"]].to_numpy()
    k_seen = pairs.k(where)
    null = Null(
        [pairs.k(land.scatter(rate, n, rng)) for _ in range(CONFIG["patterns"])]
    )
    far, chance = null.test(k_seen)

    out = dict(
        names=NAMES,
        train=int(train.sum()),
        test=int(test.sum()),
        summers=[len(learn), len(hide)],
        level=float(beta[0]),
        slope=rounded(beta[1:], 4),
        sd={k: rounded(v[1:], 5) for k, v in sd.items()},
        chain=chain,
        scores=scores,
        lead=lead,
        blocks=int(square.max() + 1),
        times=times,
        bins=bins,
        boxes=boxes,
        unit=rounded(beta[1:] / spread, 4),
        coarse=coarse,
        k=dict(
            r=rounded(R, 2),
            seen=rounded(lifted(k_seen), 3),
            mean=rounded(null.mean, 3),
            band=rounded(null.band(), 3),
            far=far,
            limit=null.limit,
            chance=chance,
        ),
        gain_year=gain(rate / (rate * area).sum(), each[CONFIG["year"]], land),
        side=SIDE,
    )
    (HERE / "fits/covariates.json").write_text(json.dumps(out))
    np.save(HERE / "fits/covariates.npy", np.log(rate))
    print({k: v for k, v in out["k"].items() if k in ("far", "limit", "chance")})
    print(
        {
            k: (
                rounded(lifted(k_seen)[[10, 20, 40]], 2),
                rounded(null.mean[[9, 19, 39]], 2),
            )
            for k in ("5, 10, 20 km",)
        }
    )
