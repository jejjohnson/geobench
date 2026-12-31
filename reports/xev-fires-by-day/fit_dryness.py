"""Tutorial 22.5: does the past weather matter, and does a law for the water say how? One or two stores of water, against memories made by hand and a neural ODE. Writes `fits/dryness.json` and `fits/dryness.npz`.

pixi run dvc repro reports/xev-fires-by-day/dvc.yaml:fit_dryness
"""

import json

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from by_day import CONFIG as SHARED, HERE, Days, Gain, fit, grouped, log_rate
from dryness import Dry, fill

from geobench.tutorials.figures import rounded
from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NEURAL = CONFIG["neural"]


def start():
    """The table, and the map of 22.1 as a share of the fires for each box."""
    days = Days()
    return days, np.log(days.share(days.map(days.known, SHARED["width"])))[:, None]


def columns_of(days):
    """The terms of 22.1."""
    return [1.0, *days.season(SHARED["waves"]), *days.season_by_place(), *days.today()]


def memory(values, span):
    """A running mean that forgets over `span` days   [box day]."""
    return pd.DataFrame(values.T).ewm(alpha=1 - np.exp(-1 / span), adjust=False).mean().to_numpy().T


class Neural(eqx.Module):
    """Stores whose filling and emptying a network decides, from what they hold and the weather of the day."""

    rates: eqx.nn.MLP
    pull: jax.Array
    slopes: jax.Array

    def __init__(self, slopes, key):
        n = NEURAL["state"]
        self.rates = eqx.nn.MLP(n + 4, 2 * n, NEURAL["width"], 1, jax.nn.tanh, key=key)
        self.pull, self.slopes = jnp.full(n, -NEURAL["pull"]), jnp.asarray(slopes)

    def __call__(self, weather, columns, offset):
        """The log rate   [box day], from weather [day box 4] and the terms of 22.1 [column box day]."""

        def day(z, today):
            into, out = jnp.split(jax.nn.softplus(jax.vmap(self.rates)(jnp.hstack([jnp.log1p(z), today]))), 2, 1)
            z = z * jnp.exp(-out) - into * jnp.expm1(-out) / (out + 1e-9)
            return z, z

        z = jax.lax.scan(day, jnp.ones((weather.shape[1], NEURAL["state"])), weather)[1]
        return offset + jnp.tensordot(self.slopes, columns, 1) + (jnp.log1p(z) @ self.pull).T


def train(seed, choose):
    """Fit the neural ODE for `choose` steps, on all known days.

    If `choose` is True, it learns from the years before `held` and says how each step does on the rest.
    """
    days, offset = start()
    terms = columns_of(days)
    first = np.asarray(days.dates.year < CONFIG["held"]) if choose is True else days.known
    rest = days.known & ~first
    seen = lambda v: v[..., : days.known.sum()]  # the known days come first, and training needs no others
    columns = jnp.stack([jnp.broadcast_to(c, days.counts.shape) for c in terms]).astype(jnp.float32)
    w = days.weather
    weather = [np.log1p(w["rain"]), np.log1p(w["thirst"]), w["heat"], w["wind"]]
    weather = jnp.asarray(np.stack([days.scaled(v).T for v in weather], -1), jnp.float32)
    counts, off = jnp.asarray(days.counts, jnp.float32), jnp.asarray(offset, jnp.float32)
    slopes = fit(days, terms, offset, first)[0].astype(np.float32)
    model = jax.tree.map(
        lambda v: v.astype(jnp.float32) if eqx.is_inexact_array(v) else v, Neural(slopes, jax.random.key(seed))
    )
    params, static = eqx.partition(model, eqx.is_inexact_array)
    score = lambda lr, use: jnp.sum(jnp.where(seen(use), seen(counts) * lr - jnp.exp(lr), 0)) / jnp.sum(jnp.where(use, counts, 0))

    def loss(params, columns, weather):
        lr = eqx.combine(params, static)(weather, columns, off)
        return -score(lr, first), score(lr, rest) if choose is True else 0.0

    many = NEURAL["steps"]
    adam = optax.chain(optax.clip_by_global_norm(NEURAL["clip"]), optax.adam(optax.cosine_decay_schedule(NEURAL["rate"], many)))

    @jax.jit
    def step(params, state, columns, weather):
        (value, held), slope = jax.value_and_grad(loss, has_aux=True)(params, columns, weather)
        change, state = adam.update(slope, state)
        return optax.apply_updates(params, change), state, value, held

    state, path = adam.init(params), []
    for _ in range(many if choose is True else choose):
        params, state, value, held = step(params, state, seen(columns), weather[: days.known.sum()])
        path.append((float(value), float(held)))
    if choose is True:
        return dict(path=np.array(path))
    return dict(log_rate=np.asarray(eqx.combine(params, static)(weather, columns, off), np.float32), path=np.array(path))


def stores(n, years=None):
    """Fit `n` stores, on the known days or on some years."""
    days, offset = start()
    model = Dry(days, offset, n)
    known = None if years is None else np.asarray((days.dates.year >= years[0]) & (days.dates.year <= years[1]))
    p = model.fit(known)
    return dict(p=p, log_rate=np.asarray(model.log_rate(p), np.float32), water=np.asarray(model.water(p), np.float32))


def run(kind, *args):
    return dict(stores=stores, train=train)[kind](*args)


def check(days, loss):
    """The exact step against diffrax, for one box."""
    how, box = CONFIG["check"], CONFIG["check"]["box"]
    n = how["days"]
    rain, thirst = (jnp.asarray(days.weather[k][box, :n]) for k in ("rain", "thirst"))
    flow = lambda t, w, _: rain[jnp.int32(t)] - loss * thirst[jnp.int32(t)] * w
    found = []
    water = jnp.zeros(())
    for day in range(n):
        inside = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, w, a, day=day: flow(day, w, a)), diffrax.Tsit5(), 0.0, 1.0, None, water,
            stepsize_controller=diffrax.PIDController(rtol=how["tolerance"], atol=how["tolerance"]),
        )
        water = inside.ys[-1]
        found.append(float(water))
    exact = np.asarray(fill(rain[:, None], thirst[:, None], loss))[:, 0]
    return float(np.abs(exact - found).max()), float(exact.max())


if __name__ == "__main__":
    days, offset = start()
    gain, terms = Gain(days), columns_of(days)
    halves = CONFIG["halves"]
    jobs = [("stores", 2), ("stores", 1), *(("stores", 2, h) for h in halves)]
    two, one, *half = run_jobs(run, jobs, cores=CONFIG["cores"])
    logs = {"today": log_rate(days, terms, offset, fit(days, terms, offset)[0]), "one": one["log_rate"], "two": two["log_rate"]}
    # memories by hand
    logs_of = [days.scaled(np.log1p(memory(days.weather[k], h))) for k in ("rain", "thirst") for h in CONFIG["hands"]]
    by_hand = [*terms, *logs_of]
    logs["hands"] = log_rate(days, by_hand, offset, fit(days, by_hand, offset)[0])
    # the network: how many steps, and then every seed
    path = train(CONFIG["seed"], True)["path"]
    steps = int(np.argmax(path[:, 1])) + 1
    print("steps", steps, path[[0, steps - 1, -1]])
    nets = run_jobs(run, [("train", s, steps) for s in NEURAL["seeds"]], cores=CONFIG["cores"])
    for s, net in zip(NEURAL["seeds"], nets, strict=True):
        logs[f"net{s}"] = net["log_rate"]
    logs["nets"] = np.log(np.mean([np.exp(v["log_rate"]) for v in nets], 0))
    sums = {k: gain(v) for k, v in logs.items()}
    scores = {k: gain.said(v) for k, v in sums.items()}
    more = {f"{a} over {b}": gain.said(sums[a] - sums[b]) for a, b in CONFIG["against"]}
    for k, v in (scores | more).items():
        print(k, {a: rounded(b, 4) for a, b in v.items()})

    model = Dry(days, offset, 2)
    loss, most, pull, _ = (np.asarray(v) for v in model.split(two["p"]))
    order = np.argsort(-loss)
    loss, most, pull = loss[order], most[order], pull[order]
    print("stores", loss, most, pull)
    parts = lambda p, n: [rounded(np.asarray(v), 5) for v in Dry(days, offset, n).split(p)[:3]]
    water = np.asarray(two["water"])[order]
    drier = -np.tensordot(pull, np.log1p(water / most[:, None, None]), 1)  # what the stores do to the log rate

    # how the rate comes back after a day of rain, in air of a given thirst
    back = {}
    for thirst in CONFIG["after"]["thirst"]:
        rain = np.r_[CONFIG["after"]["rain"], np.zeros(CONFIG["after"]["days"])]
        w = np.stack([np.asarray(fill(jnp.asarray(rain)[:, None], jnp.full((len(rain), 1), float(thirst)), k))[:, 0] for k in loss])
        back[thirst] = rounded(np.exp(-pull @ np.log1p(w / most[:, None])), 4)
    # hidden boxes and days in groups by what the stores say, and what came against what the weather of the day expects
    hidden = gain.hidden
    v = drier[:, hidden].ravel()
    group = grouped(v, CONFIG["groups"])
    total = lambda x: np.bincount(group, np.asarray(x)[:, hidden].ravel())
    rise = days.counts[:, hidden].sum()
    even = lambda lr: total(np.exp(lr)) * rise / np.exp(lr[:, hidden]).sum()
    groups = dict(
        at=rounded(np.exp(total(drier) / np.bincount(group)), 4),
        came=total(days.counts).tolist(),
        today=rounded(even(logs["today"]), 1),
        two=rounded(even(logs["two"]), 1),
    )
    first, last = (days.dates.get_loc(d) for d in CONFIG["story"])
    spots = {}
    for name, (north, east) in CONFIG["spots"].items():
        box = days.nearest(north, east)
        spots[name] = dict(
            rain=rounded(days.weather["rain"][box, first : last + 1], 1),
            thirst=rounded(days.weather["thirst"][box, first : last + 1], 1),
            water=[rounded(w[box, first : last + 1], 2) for w in water],
            factor=rounded(np.exp(drier[box, first : last + 1]), 3),
        )
    year = days.dates.year.to_numpy()
    expected = {k: {int(y): float(np.exp(logs[k][:, year == y]).sum()) for y in np.unique(year)} for k in ("today", "two")}
    out = dict(
        scores=scores,
        more=more,
        steps=steps,
        stores=dict(two=[rounded(v, 5) for v in (loss, most, pull)], one=parts(one["p"], 1), halves=[parts(h["p"], 2) for h in half]),
        across=[gain.said(gain(h["log_rate"])) for h in half],
        back=back,
        groups=groups,
        spots=spots,
        thirst={name: float(np.median(days.weather["thirst"][:, days.dates.month == m])) for name, m in CONFIG["months"].items()},
        expected=expected,
        check=check(days, float(loss[1])),
        network=dict(numbers=int(sum(v.size for v in jax.tree.leaves(eqx.filter(Neural(np.zeros(len(terms)), jax.random.key(0)), eqx.is_inexact_array)))), stores=len(two["p"]), today=len(terms)),
    )
    print(out["stores"], back, groups, out["check"], out["network"])
    (HERE / "fits/dryness.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/dryness.npz", today=np.float32(logs["today"]), two=np.float32(logs["two"]), drier=np.float32(drier))
