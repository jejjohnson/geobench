"""The numbers of tutorial 13.1: a Gaussian process under the location of the wettest day, by NUTS and by votes, and its tests at gauges that it hasn't seen."""

import json
import time

import group
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from fields import CONFIG as FIELDS, HERE, again, ball, draw, learn, sheet
from network import CENTRE, REACH, alone, apart, law, neighbours
from numpyro.diagnostics import split_gelman_rubin
from pyrox_gp import GPPrior, gp_sample
from rain import gauges, judged, stations, summed_up, votes_of
from scipy.stats import spearmanr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ONE = np.array([1, 0, 0])  # only the location is a field; the other two are the same everywhere
ENDS = FIELDS["ends"]
told = lambda draws, axis=0: np.moveaxis(np.quantile(draws, ENDS, axis=axis), 0, -1)


def model(X, y, seen):
    """The wettest days `y` (station, year) under one field of log-locations."""
    prior = {k: v[0] for k, v in FIELDS["kinds"]["rain"].items()}
    middle, wide = FIELDS["length"]
    mean = numpyro.sample("mean", dist.Normal(CENTRE[0], REACH[0]))
    relative = numpyro.sample("relative", dist.Normal(CENTRE[1], REACH[1]))
    shape = numpyro.sample("shape", dist.Normal(CENTRE[2], REACH[2]))
    size = numpyro.sample("size", dist.HalfNormal(prior["size"]))
    own = numpyro.sample("own", dist.HalfNormal(FIELDS["own"] * prior["size"]))
    length = numpyro.sample("length", dist.LogNormal(middle, wide))
    # what neighbours share, and what a place shares with nobody
    kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.White(own**2)
    field = GPPrior(kernel, X, mean_fn=lambda X: jnp.full(len(X), mean))
    a = gp_sample("a", field)
    v = jnp.stack([a, jnp.full(len(X), relative), jnp.full(len(X), shape)], 1)
    group.write(law(v[:, None]), y, seen)


def by_nuts(X, y):
    """The chains of the model, in the units of the votes."""
    fill, seen = group.packed(y)
    first = {k: jnp.asarray(float(v)) for k, v in CONFIG["first"].items()}
    first["a"] = jnp.asarray(np.log(np.nanmean(y, 1)) - CONFIG["below"])
    run = group.nuts(model, first, CONFIG["warm"], CONFIG["draws"])
    start = time.perf_counter()
    run.run(jax.random.PRNGKey(CONFIG["seed"]), jnp.asarray(X), jnp.asarray(fill), jnp.asarray(seen))
    each = jax.block_until_ready(run.get_samples(group_by_chain=True))
    seconds = time.perf_counter() - start
    names = ("mean", "relative", "shape", "size", "own", "length")
    return dict(
        seconds=seconds,
        failed=int(run.get_extra_fields()["diverging"].sum()),
        rhat=max(float(split_gelman_rubin(np.asarray(each[k]))) for k in names),
        dials={k: told(np.asarray(run.get_samples()[k])).tolist() for k in names},
        stations=told(np.exp(np.asarray(run.get_samples()["a"]))).tolist(),
    )


def storms(y, away):
    """How alike the ranks of two stations are in the years that both have: (pair, distance in km, correlation)."""
    rows = []
    for i in range(len(y)):
        for j in range(i):
            both = np.isfinite(y[i]) & np.isfinite(y[j])
            if both.sum() >= CONFIG["common"]:
                rows.append((away[i, j], spearmanr(y[i, both], y[j, both])[0]))
    return np.array(rows)


def alike(rows):
    """The reach of the storms: the correlation c exp(−d / r) that fits those of the pairs best."""
    best = (np.inf,)
    for c in np.linspace(*CONFIG["alike"]["strength"]):
        for r in np.linspace(*CONFIG["alike"]["reach"]):
            off = ((rows[:, 1] - c * np.exp(-rows[:, 0] / r)) ** 2).sum()
            best = min(best, (off, float(c), float(r)))
    return best[1:]


def tested(fit, where, y, seen, tops, Z, away):
    """Rows of nats and passed heights at the gauges that no fit has seen, for the field and its rivals."""
    group_fit = learn(fit.votes, fit.X, sheet("rain", [0, 0, 0], alone=ONE), seed=CONFIG["seed"])
    nearest = away.argmin(1)
    draws = dict(
        field=draw(fit, Z, seed=CONFIG["seed"]),
        group=draw(group_fit, Z, seed=CONFIG["seed"]),
        nearest=alone(tops, CONFIG["seed"])[:, nearest],
    )
    parts = dict(all=np.full(len(where), True))
    near = away.min(1)
    for low, high in zip(CONFIG["far"][:-1], CONFIG["far"][1:], strict=True):
        parts[f"far {low}"] = (near >= low) & (near < high)
    for low, high in zip(CONFIG["high"][:-1], CONFIG["high"][1:], strict=True):
        parts[f"high {low}"] = (where.altitude >= low) & (where.altitude < high)
    out = {}
    for name, d in draws.items():
        nats, chance = judged(d, y)
        out[name] = {k: summed_up(nats, chance, np.asarray(p)) for k, p in parts.items()}
        if name == "field":
            # where the location itself is off: the middle of the chances of each gauge
            off = np.nanmean(chance, 1)
    # the stations of chapter 12, each left out with its tenth
    folds = np.random.default_rng(CONFIG["seed"]).permutation(len(tops)) % CONFIG["folds"]
    nats, chance = (np.full(tops.shape, np.nan) for _ in range(2))
    for k in range(CONFIG["folds"]):
        out_ = folds == k
        d = draw(again(fit, fit.votes.without(out_), seed=CONFIG["seed"]), np.asarray(fit.X)[out_], seed=CONFIG["seed"])
        nats[out_], chance[out_] = judged(d, tops[out_])
    return out, summed_up(nats, chance), off, {k: int(p.sum()) for k, p in parts.items()}


if __name__ == "__main__":
    where, years, y = stations()
    X, votes = ball(where.lat, where.lon), votes_of(y, seed=CONFIG["seed"])
    new, tops = gauges()
    Z = ball(new.lat, new.lon)
    away = apart(np.r_[new.lat, where.lat], np.r_[new.lon, where.lon])
    away = away[: len(new), len(new) :]
    fit = learn(votes, X, sheet("rain", ONE), seed=CONFIG["seed"])
    if fit.worth() < CONFIG["least"]:
        raise ValueError(f"the draws of the dials are worth only {fit.worth():.0f}")
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    C = ball(cells["lat"], cells["lon"])
    blocks = np.array_split(np.arange(len(C)), CONFIG["blocks"])
    maps = {
        k: np.concatenate(
            [told(np.exp(draw(fit, C[b], own=o, seed=CONFIG["seed"])[..., 0]), 0) for b in blocks]
        )
        for k, o in (("smooth", False), ("place", True))
    }
    common = draw(fit, C[:1], own=False, seed=CONFIG["seed"])[:, 0]
    tests, left_out, off, counts = tested(fit, new, tops, None, y, Z, away)

    # one lengthscale at a time
    dial = []
    for length in np.geomspace(*CONFIG["dial"][:2], CONFIG["dial"][2]):
        narrow = sheet("rain", ONE)._replace(
            length=jnp.tile(jnp.array([np.log(length), 1e-6]), (3, 1))
        )
        one = learn(votes, X, narrow, last=CONFIG["dial_last"], seed=CONFIG["seed"])
        nats, _ = judged(draw(one, Z, many=CONFIG["dial_draws"], seed=CONFIG["seed"]), tops)
        size, own = one.told()["size"][0][0], one.told()["own"][0][0]
        dial.append(
            dict(
                length=float(length),
                evidence=one.evidence,
                size=size,
                own=own,
                nats=float(np.nanmean(nats)),
            )
        )
        print({k: round(v, 3) for k, v in dial[-1].items()}, flush=True)

    # each station's vote on its location, if the other two numbers are the common ones
    W = np.einsum("jab,jcb->jac", votes.A, votes.A)
    others = common[:, 1:].mean(0)
    weight = W[:, 0, 0]
    vote = (votes.h[:, 0] - W[:, 0, 1:] @ others) / weight
    pairs = storms(y, apart(where.lat, where.lon))
    out = dict(
        nuts=by_nuts(X, y),
        votes=fit.told() | dict(worth=fit.worth(), evidence=fit.evidence),
        common=told(common).tolist(),
        vote=[vote.tolist(), (weight**-0.5).tolist()],
        tests=tests,
        left_out=left_out,
        counts=counts,
        off=off.tolist(),
        dial=dial,
        storms=dict(
            reach=alike(pairs),
            near=float(pairs[pairs[:, 0] < CONFIG["close"], 1].mean()),
        ),
        nearest=dict(
            stations=float(np.median(neighbours(where)[1])),
            gauges=float(np.median(away.min(1))),
        ),
    )
    (HERE / "fits/location.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/location.npz", **{k: v.astype("f4") for k, v in maps.items()})
    print(json.dumps({k: out[k] for k in ("votes", "common", "left_out", "counts", "storms", "nearest")}))
    print({k: v for k, v in out["nuts"].items() if k != "stations"})
    for k, v in tests.items():
        print(k, {a: (round(b["nats"], 3), np.round(b["passed"], 1).tolist()) for a, b in v.items()})
