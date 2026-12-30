"""Tutorial 11.1: the slope of the location is what a small network says. What Madrid's record makes of it, what the network may look at, what its size and its prior do, what happens without a prior, and made-up records with a known curve. Writes `fits/neural_ode.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
from laws import three
from maps import YEARS
from node import KINDS, SPAN, believed, curves, follow, network
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level
from rivals import line, record, smooth, still
from scipy.stats import genextreme
from weigh import HERE, foreseen, posterior

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jax.random.key(CONFIG["seed"])
T100 = float(CONFIG["period"])
RIVALS = dict(still=still, line=line, smooth=smooth)
at = lambda year: int(year - SPAN[0])


def level(said, curves, period=T100):
    """The return level of every year, °C: (draw, year)."""
    up = gev_return_level(period, 0.0, jnp.asarray(said.scale), jnp.asarray(said.shape))
    return np.asarray(curves[said.curve]) + np.asarray(up)[:, None]


def told(said, curves):
    """What the page says about a fit."""
    where, high = np.asarray(curves[said.curve]), level(said, curves)
    early, late = CONFIG["compared"]
    rise = lambda a, b: 10 * (where[:, at(b)] - where[:, at(a)]) / (b - a)
    return dict(
        evidence=said.evidence,
        worth=said.worth,
        location=np.round(three(where), 3).tolist(),
        level=np.round(three(high), 3).tolist(),
        scale=three(said.scale),
        shape=three(said.shape),
        early=three(rise(*early)),
        late=three(rise(*late)),
        faster=float((rise(*late) > rise(*early)).mean()),
        rise=three(rise(YEARS[0], YEARS[-1])),
    )


def later(y, curves, key):
    """Fits that end early, asked about the years that came next: log-score of those years, nats."""
    out = {}
    for split in CONFIG["splits"]:
        said = posterior(key, y, curves, split >= YEARS)
        next_ones = (split < YEARS) & (split + CONFIG["next"] >= YEARS)
        out[str(split)] = float(foreseen(said, curves, y)[next_ones].sum())
    return out


def trained(y, seen, key):
    """Many steps of Adam on the likelihood alone, as a network is usually trained: the fit after some numbers of steps, for some random starts."""
    asked = CONFIG["trained"]
    tool = optax.adam(asked["rate"])
    years = SPAN

    def loss(p):
        net, log_s, shape = p
        where = follow(net, years=years)[: len(y)]
        each = gev_log_prob(y, where, jnp.exp(log_s), shape)
        return -jnp.where(seen, each, 0.0).sum()

    def step(carry, _):
        p, state = carry
        moves, state = tool.update(jax.grad(loss)(p), state)
        return (optax.apply_updates(p, moves), state), None

    def run(key):
        net = believed(key)
        net = net._replace(start=jnp.array(0.0), push=jnp.array(0.0))
        scale, shape = asked["law"]
        p = (net, jnp.log(jnp.array(scale)), jnp.array(shape))
        carry, out, done = (p, tool.init(p)), [], 0
        for steps in asked["steps"]:
            carry = jax.lax.scan(step, carry, None, length=steps - done)[0]
            done = steps
            net, log_s, shape = carry[0]
            where = follow(net, years=years)
            each = gev_log_prob(y, where[: len(y)], jnp.exp(log_s), shape)
            out.append((where, each, jnp.exp(log_s), shape))
        return out

    return jax.jit(jax.vmap(run))(jax.random.split(key, asked["starts"]))


def truths(t):
    """The made-up locations, °C, for years counted from the first one."""
    asked = CONFIG["made"]
    m, rise = asked["law"][0], asked["rise"]
    n, half = len(YEARS) - 1, asked["bend"]
    return dict(
        still=m + 0 * t,
        line=m + rise * t / n,
        bend=m + rise * np.maximum(t - half, 0) / (n - half),
        wave=m
        + rise * t / n / 2
        + asked["wave"] * np.sin(2 * np.pi * t / asked["turn"]),
    )


def made(pools, names=("still", "line", "bend", "wave")):
    """Records with a known curve: how far off the 100-year level of the last year is, and of one after it, and how often the range holds it."""
    asked = CONFIG["made"]
    rng = np.random.default_rng(CONFIG["seed"])
    _, s, xi = asked["law"]
    t = SPAN - SPAN[0]
    up = genextreme.isf(1 / T100, -xi, loc=0, scale=s)
    out = {}
    known = truths(t.astype(float))
    for name in names:
        where = known[name]
        found = {k: [] for k in pools}
        worths = {k: [] for k in pools}
        for i in range(asked["records"]):
            y = genextreme.rvs(-xi, loc=where[: len(YEARS)], scale=s, random_state=rng)
            for k, pool in pools.items():
                said = posterior(
                    jax.random.fold_in(KEY, i), y, pool, many=asked["draws"]
                )
                high = level(said, pool)
                found[k].append(
                    three(high[:, [at(YEARS[-1]), at(YEARS[-1]) + asked["after"]]])
                )
                worths[k].append(said.worth)
        out[name] = {}
        for k, v in found.items():
            v = np.array(v)  # (record, year, middle and ends)
            true = where[[at(YEARS[-1]), at(YEARS[-1]) + asked["after"]]] + up
            out[name][k] = dict(
                typical=np.median(abs(v[:, :, 0] - true), 0).tolist(),
                off=np.median(v[:, :, 0] - true, 0).tolist(),
                holds=((v[:, :, 1] < true) & (true < v[:, :, 2])).mean(0).tolist(),
                wide=np.median(v[:, :, 2] - v[:, :, 1], 0).tolist(),
                worth=float(np.quantile(worths[k], 0.05)),
            )
        print(
            name,
            {
                k: np.round(v["typical"] + v["holds"], 2).tolist() + [round(v["worth"])]
                for k, v in out[name].items()
            },
            flush=True,
        )
    return out


if __name__ == "__main__":
    y, many = record(), 2 ** CONFIG["log_curves"]
    out = dict(years=[int(YEARS[0]), int(YEARS[-1]), int(SPAN[-1])], maxima=y.tolist())
    out["fits"], out["later"] = {}, {}
    pools = {}
    for i, name in enumerate((*KINDS, *RIVALS)):
        key = jax.random.fold_in(KEY, i)
        pool = curves(key, many, name) if name in KINDS else RIVALS[name](key, many)
        said = posterior(KEY, y, pool)
        out["fits"][name] = told(said, pool)
        out["later"][name] = later(y, pool, KEY)
        if name == "both":
            kept = said.curve[:: len(said.curve) // CONFIG["kept"]][: CONFIG["kept"]]
            nets = [network(key, many, n) for n in kept]
            out["nets"] = [
                [np.round(v, 4).tolist() for v in map(np.asarray, net)] for net in nets
            ]
            s = np.diff(np.asarray(pool[: 2**14, : len(YEARS)]), axis=1)
            out["prior_slope"] = float(10 * s.std())
        if name in CONFIG["made"]["log_curves"]:
            pools[name] = pool[: 2 ** CONFIG["made"]["log_curves"][name]]
        f = out["fits"][name]
        print(
            name,
            round(f["evidence"], 2),
            round(f["worth"]),
            *(np.round(f[k], 2) for k in ("early", "late", "rise", "scale", "shape")),
            "2025",
            f["location"][75],
            f["level"][75],
            "2075",
            f["location"][125],
            f["level"][125],
            round(f["faster"], 2),
            {k: round(v, 1) for k, v in out["later"][name].items()},
            flush=True,
        )
    del pool
    out["dials"] = {"push": {}, "hidden": {}}
    for dial, values in CONFIG["dials"].items():
        for v in values:
            pool = curves(jax.random.fold_in(KEY, 99), many // 2, **{dial: v})
            said = posterior(KEY, y, pool)
            f = told(said, pool)
            out["dials"][dial][str(v)] = {
                k: f[k] for k in ("evidence", "worth", "location", "rise", "scale")
            }
            print(
                dial,
                v,
                round(f["evidence"], 2),
                round(f["worth"]),
                f["location"][75],
                f["location"][125],
                np.round(f["rise"], 2),
                flush=True,
            )
    split = CONFIG["trained"]["split"]
    seen = split >= YEARS
    out["trained"] = []
    for steps, (where, each, s, xi) in zip(
        CONFIG["trained"]["steps"], trained(jnp.asarray(y), seen, KEY), strict=True
    ):
        each = np.asarray(each)
        row = dict(
            steps=steps,
            location=np.round(where, 2).tolist(),
            seen=each[:, seen].sum(1).tolist(),
            later=each[:, ~seen].sum(1).tolist(),
            scale=np.asarray(s).tolist(),
            shape=np.asarray(xi).tolist(),
        )
        out["trained"].append(row)
        print(
            steps,
            *(np.round(row[k], 1) for k in ("seen", "later", "scale", "shape")),
            np.round(where[:, [50, 75]], 1).tolist(),
        )
    said = posterior(KEY, y, pools["both"], seen)
    out["believer"] = dict(
        location=np.round(three(np.asarray(pools["both"][said.curve])), 2).tolist(),
        seen=float(foreseen(said, pools["both"], y)[seen].sum()),
        later=float(foreseen(said, pools["both"], y)[~seen].sum()),
    )
    print(
        "with the prior", {k: v for k, v in out["believer"].items() if k != "location"}
    )
    out["made"] = made(pools)
    # does a network that may push harder find the wave?
    push = CONFIG["made"]["push"]
    pool = curves(jax.random.fold_in(KEY, 98), many, push=push)
    out["pushed"] = made(dict(both=pool), ("wave",))["wave"]["both"]
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/neural_ode.json").write_text(json.dumps(out))
