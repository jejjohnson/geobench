"""The numbers of tutorial 6.5: four networks that copy the grid model in boxes of 200 m,
what their gradients are worth, and what nine sites emit by each of them.

`python fit_emulator.py <name>` trains one (`values`, `slopes`, `walls` or `shares`) and writes
`fits/copy_<name>.eqx`; `python fit_emulator.py score` puts all of them to new winds.
"""

import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from grid import HERE, miss, save
from transport import BOX, CONFIG as AIR, KEEP, MINUTE, M, coarse_minute, copy, down, footprints, on_boxes, swirls, truth

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RATE = AIR["rate"] / 3600 / BOX**2  # kg/m2/s: the whole leak in one box
SIZE = RATE * MINUTE  # kg/m2: the gas of a minute, by which the networks count
PRINT = 1e-2 * MINUTE  # s: how large a footprint is, about


class Layers(eqx.Module):
    """Layers that look at the neighbours, on a square without edges."""

    layers: list

    def __init__(self, into, out, *, key):
        rule = CONFIG["net"]
        wide = [into] + [rule["wide"]] * rule["deep"] + [out]
        keys = jax.random.split(key, len(wide) - 1)
        self.layers = [
            eqx.nn.Conv2d(a, b, rule["look"], padding=rule["look"] // 2, padding_mode="CIRCULAR", key=k)
            for a, b, k in zip(wide[:-1], wide[1:], keys, strict=True)
        ]
        last = self.layers[-1]
        self.layers[-1] = eqx.tree_at(lambda c: (c.weight, c.bias), last, (last.weight * rule["start"], last.bias * 0))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.silu(layer(x))
        return self.layers[-1](x)


class Plain(eqx.Module):
    """Gas, winds and leak go in, and what changes in a minute comes out."""

    net: Layers

    def __init__(self, *, key):
        self.net = Layers(4, 1, key=key)

    def __call__(self, c, u, v, q):
        x = jnp.stack([c / SIZE, u / CONFIG["net"]["wind"], v / CONFIG["net"]["wind"], q / RATE])
        return c + q * MINUTE + SIZE * self.net(x)[0]


class Walls(eqx.Module):
    """Only the winds go in. Out come weights: which part of which nearby box crosses each
    wall. So the step is linear in the gas, and nothing gets lost. But a box may give more
    than it has."""

    net: Layers

    def __init__(self, *, key):
        self.net = Layers(2, 18, key=key)

    def __call__(self, c, u, v, q):
        weights = self.net(jnp.stack([u / CONFIG["net"]["wind"], v / CONFIG["net"]["wind"]])).reshape(2, 9, M, M)
        c = c + q * MINUTE / 2  # half of the new gas moves for the whole minute, half not at all
        for axis, flow, w in ((-1, u, weights[0]), (-2, v, weights[1])):
            s = flow * MINUTE / BOX
            # what the mean wind sweeps through the wall: the last box, and the ones behind it
            swept = [jnp.where(s > 0, jnp.roll(c, k, axis), jnp.roll(c, -1 - k, axis)) * jnp.clip(jnp.abs(s) - k, 0, 1) for k in range(CONFIG["net"]["reach"])]
            near = jnp.stack([jnp.roll(c, (-i, -j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)])
            near = jnp.where(s > 0, near, jnp.roll(near, -1, axis))  # the boxes around the one behind the wall
            flux = jnp.sign(s) * sum(swept) + (w * near).sum(0)
            c = c - (flux - down(flux, axis))
        return c + q * MINUTE / 2


class Shares(eqx.Module):
    """Only the winds go in. Out come shares: how much of the gas of a box ends up in each
    box around it. They're all positive and add up to one, so gas is never lost, never
    less than none, and the step is linear in it."""

    net: Layers

    def __init__(self, *, key):
        self.net = Layers(2, (2 * CONFIG["net"]["reach"] + 1) ** 2, key=key)

    def __call__(self, c, u, v, q):
        r = CONFIG["net"]["reach"]
        dy, dx = (d.reshape(-1, 1, 1) for d in np.mgrid[-r : r + 1, -r : r + 1])
        east, north = ((f + down(f, axis)) / 2 * MINUTE / BOX for f, axis in ((u, -1), (v, -2)))
        # without the network: a round cloud, one mean wind away. The network moves it about.
        cloud = -((dx - east) ** 2 + (dy - north) ** 2) / (2 * CONFIG["net"]["cloud"] ** 2)
        share = jax.nn.softmax(cloud + self.net(jnp.stack([u / CONFIG["net"]["wind"], v / CONFIG["net"]["wind"]])), 0)
        out = share * (c + q * MINUTE / 2)  # half of the new gas moves for the whole minute, half not at all
        y, x = np.mgrid[:M, :M]
        return out[np.arange(len(dy))[:, None, None], (y - dy) % M, (x - dx) % M].sum(0) + q * MINUTE / 2


NETS = dict(values=Plain, slopes=Plain, walls=Walls, shares=Shares)


def cases(rule, leaks, fine=False):
    """Winds on the boxes, maps of leaks, the gas after each minute, sensors and their
    footprints: everything from the fine model. With `fine` the winds on its walls too."""
    rng = np.random.default_rng(rule["seed"])
    edge = AIR["rim"] + 1
    place = lambda n: np.stack([rng.integers(edge, M - edge, n), rng.integers(edge, M - edge, n)], 1)
    out = []
    for _ in range(rule["winds"]):
        u, v = swirls(rng, rule["steps"])
        q = np.zeros((M, M), "float32")
        for a, b in place(leaks):
            q[a, b] += RATE * rng.uniform(*CONFIG["leak"])
        where = place(rule["sensors"])
        eye = np.zeros((len(where), M, M), "float32")
        eye[np.arange(len(where)), where[:, 0], where[:, 1]] = 1
        out.append((*on_boxes(u, v), q, truth(u, v, q), eye, footprints(u, v, eye), *((u, v) if fine else ())))
    return [jnp.asarray(np.stack([np.asarray(o[i]) for o in out])) for i in range(len(out[0]))]


def prints(step, winds, q, eye):
    """The footprints of a copy, around the leaks q."""
    _, pull = jax.vjp(lambda q: copy(step, winds, q)[-1], q)
    return jax.vmap(lambda w: pull(w)[0])(eye)


def train(name):
    rule, data = dict(CONFIG["fit"]), cases(CONFIG["train"], CONFIG["train"]["leaks"])
    net = NETS[name](key=jax.random.PRNGKey(rule["seed"]))
    if name == "slopes":  # it goes on from the copy of the gas: a round with slopes takes five times as long
        rule |= CONFIG["more"]
        net = eqx.tree_deserialise_leaves(HERE / "fits/copy_values.eqx", net)
    plan = optax.adam(optax.cosine_decay_schedule(rule["rate"], rule["rounds"], rule["last"]))
    chain = optax.chain(optax.clip_by_global_norm(rule["clip"]), plan)
    state = chain.init(eqx.filter(net, eqx.is_array))
    weight = CONFIG["slope"] if name == "slopes" else 0.0
    gas, seen = (data[3] ** 2).mean(), (data[5] ** 2).mean()

    def loss_of(net, batch):
        def one(u, v, q, c, eye, foot):
            value = ((copy(net, (u, v), q) - c) ** 2).mean() / gas
            slope = ((prints(net, (u, v), q, eye) - foot) ** 2).mean() / seen if weight else 0.0
            return value + weight * slope

        return jax.vmap(one)(*batch).mean()

    @eqx.filter_jit
    def better(net, state, batch):
        loss, grads = eqx.filter_value_and_grad(loss_of)(net, batch)
        move, state = chain.update(grads, state)
        return eqx.apply_updates(net, move), state, loss

    rng, kept, began = np.random.default_rng(rule["seed"]), [], time.time()
    for i in range(rule["rounds"]):
        pick = rng.integers(0, len(data[0]), rule["batch"])
        net, state, loss = better(net, state, [d[pick] for d in data])
        kept.append(float(loss))
        if i % 100 == 99:
            print(name, i + 1, round(float(np.mean(kept[-100:])), 4), round(time.time() - began), "s", flush=True)
    eqx.tree_serialise_leaves(HERE / f"fits/copy_{name}.eqx", net)


def models(k=0.0):
    """Every copy, and the same scheme as the teacher's on boxes."""
    out = dict(plain=lambda c, u, v, q: coarse_minute(k, c, u, v, q))
    for name, kind in NETS.items():
        net = kind(key=jax.random.PRNGKey(0))
        out[name] = eqx.tree_deserialise_leaves(HERE / f"fits/copy_{name}.eqx", net)
    return out


def nine(data, teacher, step, wrong):
    """The rates of nine sites from twelve sensors, by Gauss and Newton's steps with the
    gradients of one model. Rates are in units of the station's, with a prior around 1. The
    fit is told how `wrong` the model's gas usually is, and trusts the sensors that much less."""
    rule, edge = CONFIG["sites"], AIR["rim"] + 1
    side, apart = round(rule["count"] ** 0.5), rule["apart"]
    spots = [(M // 2 + apart * (i - side // 2), edge + 1 + apart * j) for i in range(side) for j in range(side)]
    rng, at = np.random.default_rng(rule["seed"]), jnp.asarray(rule["minutes"]) - 1
    rows, columns = np.array(spots).T
    spread = lambda s: jnp.zeros((M, M)).at[rows, columns].set(s * RATE)
    run = truth if teacher else lambda u, v, q: copy(step, (u, v), q)
    say = lambda s, u, v, eye: jnp.einsum("tyx,syx->ts", run(u, v, spread(s))[at], eye).ravel() / SIZE

    @jax.jit
    def newton(s, u, v, eye, seen, weight):
        now, push = jax.vjp(lambda s: say(s, u, v, eye), s)
        slope = jax.vmap(lambda w: push(w)[0])(jnp.eye(len(now)))
        left = weight * slope.T @ slope + jnp.eye(len(s))
        return s + jnp.linalg.solve(left, weight * slope.T @ (seen - now) - (s - 1))

    found, real = [], []
    for u, v, fine, eye in zip(data["u"], data["v"], data["fine"], data["eye"], strict=True):
        rates = np.exp(rng.normal(size=len(spots)) * rule["spread"])
        seen = np.einsum("tyx,syx->ts", np.asarray(truth(*fine, spread(rates)))[np.asarray(at)], eye).ravel() / SIZE
        typical = np.sqrt((seen**2).mean())
        seen = seen + rng.normal(size=seen.shape) * rule["noise"] * typical
        guess, weight = jnp.ones(len(spots)), 1 / ((rule["noise"] ** 2 + wrong**2) * typical**2)
        for _ in range(CONFIG["steps"]):
            guess = newton(guess, *(fine if teacher else (u, v)), eye, seen, weight)
        found.append(np.asarray(guess))
        real.append(rates)
    found, real = np.array(found), np.array(real)
    return dict(found=found, real=real, off=float(np.sqrt(((found - real) ** 2).mean())), total=float(np.median(np.abs(found.sum(1) / real.sum(1) - 1))), rows=rows, columns=columns)


def score():
    rule = CONFIG["test"]
    worlds = {}
    for name, gust in dict(usual=1.0, hard=CONFIG["hard"]).items():
        AIR["wind"]["gust"] *= gust
        u, v, q, c, eye, foot, *fine = (np.asarray(a) for a in cases(rule, 1, True))
        AIR["wind"]["gust"] /= gust
        worlds[name] = dict(u=u, v=v, q=q, c=c, eye=eye, foot=foot, fine=list(zip(*fine, strict=True)))
    run = lambda step: jax.jit(jax.vmap(lambda u, v, q: copy(step, (u, v), q)))
    w = worlds["usual"]
    # the old scheme's K, and how wrong each model usually is, come from winds of their own
    tu, tv, tq, tc, *_ = (np.asarray(a) for a in cases(CONFIG["tune"], 1))
    tuned = lambda step: float(np.median(miss(np.asarray(run(step)(tu, tv, tq))[:, -1], tc[:, -1], (1, 2))))
    best = min(CONFIG["rival"], key=lambda k: tuned(models(k)["plain"]))
    out, maps = dict(best=best, names=list(NETS)), dict(c=w["c"][:, -1], q=w["q"], foot=w["foot"], eye=w["eye"])
    for name, step in models(best).items():
        row = {}
        for world, d in worlds.items():
            say = np.asarray(run(step)(d["u"], d["v"], d["q"]))
            feet = np.asarray(jax.jit(jax.vmap(lambda u, v, q, e, step=step: prints(step, (u, v), q, e)))(d["u"], d["v"], d["q"], d["eye"]))
            row[world] = dict(gas=miss(say, d["c"], (0, 2, 3)), slopes=float(miss(feet, d["foot"])), each=miss(feet, d["foot"], (1, 2, 3)), one=miss(say[:, -1], d["c"][:, -1], (1, 2)))
            row[world]["kept"] = (say.sum((2, 3)) / d["c"].sum((2, 3))).mean(0)
            if world == "usual":
                maps[f"c_{name}"], maps[f"foot_{name}"] = say[:, -1], feet
        # twice the leak must be twice the gas
        twice = np.asarray(run(step)(w["u"], w["v"], 2 * w["q"]))[:, -1]
        row["twice"] = float(miss(twice, 2 * maps[f"c_{name}"]))
        row["sites"] = nine(w, False, step, tuned(step))
        row["sites"]["wrong"] = tuned(step)
        out[name] = row
        print(name, "gas", row["usual"]["gas"][[0, 9, 29]].round(3), "slopes", round(row["usual"]["slopes"], 3), "hard", row["hard"]["gas"][-1].round(3), round(row["hard"]["slopes"], 3), "twice", round(row["twice"], 3), "sites", round(row["sites"]["off"], 2), round(row["sites"]["total"], 2), flush=True)
    out["teacher"] = dict(sites=nine(w, True, None, 0.0))
    for name in (*models(best), "teacher"):  # medians: a site, all nine, and both if every site is said to let go what the station does
        found, real = out[name]["sites"]["found"], out[name]["sites"]["real"]
        out[name]["half"] = [float(np.median(np.abs(f - real))) for f in (found, np.ones_like(real))] + [float(np.median(np.abs(f.sum(1) / real.sum(1) - 1))) for f in (found, np.ones_like(real))]
        print(name, "half", np.round(out[name]["half"], 2), "below zero", int((found < 0).sum()), "rms", [round(float(np.sqrt(((f - real) ** 2).mean())), 2) for f in (found, np.ones_like(real))])
    print("teacher sites", round(out["teacher"]["sites"]["off"], 2), round(out["teacher"]["sites"]["total"], 2))
    save("emulator", out)
    np.savez_compressed(HERE / "fits/emulator_maps.npz", **{k: np.asarray(v, "float32") for k, v in maps.items()})


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    score() if sys.argv[1] == "score" else train(sys.argv[1])
