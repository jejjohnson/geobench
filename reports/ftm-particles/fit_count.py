"""The numbers of tutorial 5.3: how many particles are enough. In gusts that are the same
everywhere the answer is known exactly, so every error here is a true one."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from particles import STATION, save
from scipy.stats import norm

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gust_spread import gust_spread


CONFIG = read_settings(__file__)
WIND, HEIGHT = STATION["wind"], STATION["height"]
NOSE = np.array([0.0, 0.0, CONFIG["nose"]["height"]])
BOX = np.array(CONFIG["nose"]["size"])


def walls(box):
    """The corners of a box around the nose, seen from there. It ends at the ground."""
    return np.maximum(-box / 2, [-np.inf, -np.inf, -NOSE[2]]), box / 2


def exact(at, box=None, bell=None, size=None):
    """Seconds that a particle spends in a box, over its volume   [s/m3]: the mean of the
    cloud's bell over the box, or under another bell, added up over time. Times the leak
    it is the gas in kg/m3."""
    size = np.array(CONFIG["gusts"]["size"] if size is None else size)
    t = np.linspace(0, 1, CONFIG["integral"]["points"] + 1)[1:] * 4 * at / WIND
    wide = gust_spread(t[:, None], size, np.array(CONFIG["gusts"]["memory"]))
    place = np.array([at, 0.0, NOSE[2]])
    middle = np.stack([WIND * t, 0 * t, 0 * t + HEIGHT], 1)

    def under(mid):
        if bell is not None:
            return norm.pdf(place, mid, np.hypot(wide, bell))
        low, high = walls(box)
        share = norm.cdf(place + high, mid, wide) - norm.cdf(place + low, mid, wide)
        return share / (high - low)

    up, image = under(middle), under(middle * [1, 1, -1])
    return float(np.trapezoid(up[:, 0] * up[:, 1] * (up[:, 2] + image[:, 2]), t))


def strip(at, across):
    """The same for a pixel that sees all heights   [s/m2], and for a whole strip [s/m]."""
    t = np.linspace(0, 1, CONFIG["integral"]["points"] + 1)[1:] * 4 * at / WIND
    wide = [gust_spread(t, CONFIG["gusts"]["size"][i], CONFIG["gusts"]["memory"][i]) for i in (0, 1)]
    half = CONFIG["pixel"] / 2
    along = (norm.cdf(at + half, WIND * t, wide[0]) - norm.cdf(at - half, WIND * t, wide[0])) / (2 * half)
    if across:
        along = along * (norm.cdf(half, 0, wide[1]) - norm.cdf(-half, 0, wide[1])) / (2 * half)
    return float(np.trapezoid(along, t))


@partial(jax.jit, static_argnames=("step", "full"))
def follow(key, step, size, full):
    """Each particle's own seconds in every box, under every bell, as a puff, in a pixel
    and in a strip, all over their volumes. Their mean is what a run would say.

    The steps are written out, since tracerax adds up over particles, and the noise needs
    each one's own seconds. A step uses the mean of the old and the new gust."""
    count = CONFIG["batch"]
    memory = jnp.array(CONFIG["gusts"]["memory"])
    keep = jnp.exp(-step / memory)
    first, rest = jax.random.split(key)
    gust = size * jax.random.normal(first, (count, 3))
    place = jnp.tile(jnp.array([0.0, 0.0, HEIGHT]), (count, 1))
    at = jnp.array(CONFIG["at"])
    target = jnp.stack([at, 0 * at, 0 * at + NOSE[2]], 1)  # arcs by 3
    sizes = jnp.array(CONFIG["sizes"]) if full else jnp.ones(1)
    nose = CONFIG["sizes"].index(1.0) if full else 0
    corners = [walls(s * BOX) for s in (CONFIG["sizes"] if full else [1.0])]
    low_, high_ = (jnp.array([c[i] for c in corners]) for i in (0, 1))
    rooms = (high_ - low_).prod(-1)
    bells = sizes[:, None] * jnp.array(BOX) / jnp.sqrt(12.0)
    # a puff of this age that left with a known gust: where its middle is, and its width
    age = CONFIG["puff"] * memory[1]
    fade = jnp.exp(-age / memory)
    gone = memory * (1 - fade)
    own = size * jnp.sqrt(2 * memory * (age - 2 * gone + memory * (1 - fade**2) / 2))
    bell = lambda v, s: jnp.exp(-0.5 * (v / s) ** 2) / (jnp.sqrt(2 * jnp.pi) * s)

    def go(carry, k):
        place, gust, held = carry
        toss = jax.random.normal(jax.random.fold_in(rest, k), (count, 3))
        new = keep * gust + size * jnp.sqrt(1 - keep**2) * toss
        moved = place + (jnp.array([WIND, 0.0, 0.0]) + (gust + new) / 2) * step
        # equal gusts at every height: turning back at the ground is the same as |z|
        real = moved.at[:, 2].set(jnp.abs(moved[:, 2]))
        off = real[:, None] - target  # particles, arcs, 3
        inside = ((off[:, :, None] > low_) & (off[:, :, None] < high_)).all(-1)
        half = CONFIG["pixel"] / 2
        long = jnp.abs(off[:, :, 0]) < half
        add = dict(
            box=step * inside / rooms,
            steps=inside[:, :, nose] * 1.0,
            pixel=step * (long & (jnp.abs(off[:, :, 1]) < half)) / (2 * half) ** 2,
            strip=step * long / (2 * half),
        )
        if full:
            low = moved[:, None] * jnp.array([1, 1, -1]) - target
            high = moved[:, None] - target
            flat = (bell(high[:, :, None, :2], bells[:, :2])).prod(-1)
            tall = bell(high[:, :, None, 2], bells[:, 2]) + bell(low[:, :, None, 2], bells[:, 2])
            add["bell"] = step * flat * tall
            mid = moved + jnp.array([WIND, 0.0, 0.0]) * age + new * gone
            high = mid[:, None] - target
            low = mid[:, None] * jnp.array([1, 1, -1]) - target
            add["puff"] = step * bell(high[:, :, :2], own[:2]).prod(-1) * (bell(high[:, :, 2], own[2]) + bell(low[:, :, 2], own[2]))
        return (moved, new, jax.tree.map(jnp.add, held, add)), None

    arcs, kinds = len(CONFIG["at"]), len(sizes)
    held = dict(box=jnp.zeros((count, arcs, kinds)), steps=jnp.zeros((count, arcs)), pixel=jnp.zeros((count, arcs)), strip=jnp.zeros((count, arcs)))
    if full:
        held |= dict(bell=jnp.zeros((count, arcs, kinds)), puff=jnp.zeros((count, arcs)))
    steps = jnp.arange(round(CONFIG["until"] / step))
    (_, _, held), _ = jax.lax.scan(go, (place, gust, held), steps)
    return held


def pool(step, size=None, full=False, batches=None):
    size = jnp.array(CONFIG["gusts"]["size"] if size is None else size)
    many = batches or CONFIG["pool"] // CONFIG["batch"]
    runs = [follow(jax.random.fold_in(jax.random.PRNGKey(CONFIG["seed"]), b), step, size, full) for b in range(many)]
    return {n: np.concatenate([np.asarray(r[n]) for r in runs]) for n in runs[0]}


if __name__ == "__main__":
    at, sizes = CONFIG["at"], np.array(CONFIG["sizes"])
    one = CONFIG["sizes"].index(1.0)
    own = pool(CONFIG["step"], full=True)
    wild = lambda r, true: float(r.std() / true)  # the scatter of one particle
    out = dict(at=at, sizes=sizes, targets=[])
    for a, x in enumerate(at):
        point = exact(x, bell=np.full(3, 1e-6))
        nose = exact(x, box=BOX)
        boxes = [exact(x, box=s * BOX) for s in sizes]
        bells = [exact(x, bell=s * BOX / np.sqrt(12)) for s in sizes]
        pixel, line = strip(x, True), strip(x, False)
        hit = own["box"][:, a, one] > 0
        row = dict(
            x=x,
            point=point,
            ppm=point * STATION["rate"] / 3600,
            pixel_gas=pixel * STATION["rate"] / 3600,
            width=float(gust_spread(x / WIND, CONFIG["gusts"]["size"][1], CONFIG["gusts"]["memory"][1])),
            tall=float(gust_spread(x / WIND, CONFIG["gusts"]["size"][2], CONFIG["gusts"]["memory"][2])),
            share=float(hit.mean()),
            stays=float(own["steps"][hit, a].mean()),
            scatter=dict(
                nose=wild(own["box"][:, a, one], nose),
                steps=float(1 / np.sqrt(own["steps"][:, a].mean())),
                bodies=float(1 / np.sqrt(hit.mean())),
                pixel=wild(own["pixel"][:, a], pixel),
                # one moment: each particle is at one place, in the pixel or not
                moment=float(np.sqrt(CONFIG["film"] / (pixel * CONFIG["pixel"] ** 2))),
                strip=wild(own["strip"][:, a], line),
                puff=wild(own["puff"][:, a], point),
            ),
            # the mean of the whole pool over the exact answer
            true=dict(
                nose=float(own["box"][:, a, one].mean() / nose),
                pixel=float(own["pixel"][:, a].mean() / pixel),
                strip=float(own["strip"][:, a].mean() / line),
                puff=float(own["puff"][:, a].mean() / point),
                boxes=[float(own["box"][:, a, s].mean() / b) for s, b in enumerate(boxes)],
                bells=[float(own["bell"][:, a, s].mean() / b) for s, b in enumerate(bells)],
            ),
            box=dict(off=np.array(boxes) / point - 1, scatter=[wild(own["box"][:, a, s], point) for s in range(len(sizes))]),
            bell=dict(off=np.array(bells) / point - 1, scatter=[wild(own["bell"][:, a, s], point) for s in range(len(sizes))]),
        )
        row["needs"] = {n: [(row["scatter"][n] / w) ** 2 for w in CONFIG["wanted"]] for n in ("nose", "pixel", "strip", "puff")}
        # particles for a tenth: with the nose's box, with the cheapest wider one, as puffs
        room = CONFIG["tenth"] ** 2 - np.array(row["box"]["off"]) ** 2
        cost = np.where(room > 0, np.array(row["box"]["scatter"]) ** 2 / np.maximum(room, 1e-12), np.inf)
        row["tenth"] = dict(nose=float(cost[one]), wide=float(cost.min()), width=float(BOX[0] * sizes[cost.argmin()]), puff=(row["scatter"]["puff"] / CONFIG["tenth"]) ** 2)
        row["best"] = {}
        for kind in ("box", "bell"):
            off, loose = np.array(row[kind]["off"]), np.array(row[kind]["scatter"])
            whole = {n: np.sqrt(off**2 + loose**2 / n) for n in CONFIG["counts"]}
            row["best"][kind] = {str(n): dict(size=float(sizes[e.argmin()]), error=float(e.min())) for n, e in whole.items()}
        # groups of the usual size, counted for real
        groups = own["box"][: CONFIG["check"] // 2 * CONFIG["usual"], a, one].reshape(-1, CONFIG["usual"]).mean(1) / nose
        row["real"] = dict(says=groups, scatter=float(groups.std()), promised=row["scatter"]["nose"] / np.sqrt(CONFIG["usual"]))
        out["targets"].append(row)
        print(x, {k: np.round(v, 3) if not isinstance(v, dict) else v for k, v in row.items() if k not in ("real",)}, np.round([row["real"]["scatter"], row["real"]["promised"]], 3))
    pair = pool(CONFIG["step"], [CONFIG["gusts"]["size"][0], CONFIG["other"], CONFIG["gusts"]["size"][2]], batches=CONFIG["few"])
    n = len(pair["pixel"])
    out["pair"] = []
    for a, x in enumerate(at):
        one_, two = own["pixel"][:n, a], pair["pixel"][:, a]
        change = two.mean() - one_.mean()
        out["pair"].append(dict(x=x, change=float(change / one_.mean()), same=float((two - one_).std() / one_.mean()), apart=float(np.hypot(two.std(), one_.std()) / one_.mean())))
    print("pair", out["pair"])
    out["strides"] = []
    for step in CONFIG["steps"]:
        r = pool(step, batches=CONFIG["few"])
        out["strides"].append(dict(step=step, scatter=[wild(r["box"][:, a, 0], exact(x, box=BOX)) for a, x in enumerate(at)], mean=[float(r["box"][:, a, 0].mean() / exact(x, box=BOX)) for a, x in enumerate(at)]))
    print("strides", out["strides"])
    save("count", out)
