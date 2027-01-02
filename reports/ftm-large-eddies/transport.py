"""What tutorial 6.5 copies: gas seen from above, carried by swirls on a fine grid, and the
same told in boxes of 200 m and steps of a minute."""

import jax
import jax.numpy as jnp
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FINE, COARSE, WIND = CONFIG["fine"], CONFIG["coarse"], CONFIG["wind"]
N, TIMES = FINE["cells"], COARSE["times"]
M = N // TIMES  # boxes along a side
BOX, MINUTE = FINE["size"] * TIMES, FINE["step"] * COARSE["steps"]  # m, s
up = lambda f, axis: jnp.roll(f, -1, axis)
down = lambda f, axis: jnp.roll(f, 1, axis)
rim = np.ones((M, M))
for axis in (0, 1):
    for i in range(CONFIG["rim"]):
        rim[(i,) if axis == 0 else (slice(None), i)] = 0
        rim[(-1 - i,) if axis == 0 else (slice(None), -1 - i)] = 0
KEEP = jnp.asarray(rim, "float32")


def boxes(f):
    """Means over boxes, in the last two axes."""
    return f.reshape(*f.shape[:-2], M, TIMES, M, TIMES).mean((-3, -1))


def cells(f):
    """A value of each box for all of its cells."""
    return jnp.repeat(jnp.repeat(f, TIMES, -2), TIMES, -1)


def swirls(rng, steps):
    """Winds on the walls of the fine grid, one pair for each minute: a mean wind, and a
    stream function whose waves trade places. No air is made or lost.
    Returns u, v [minute, N, N] in m/s, on the walls ahead of each cell."""
    a, b = WIND["waves"]
    k = np.fft.fftfreq(N, 1 / N)
    size = np.hypot(k[:, None], k[None])
    shape = np.where((size >= a) & (size <= b), np.maximum(size, 1.0) ** -2.3, 0)  # gusts of k^-5/3
    draw = lambda: np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * shape).real
    one, two = draw(), draw()
    t = np.arange(steps) * MINUTE / WIND["turns"] * 2 * np.pi
    psi = np.cos(t)[:, None, None] * one + np.sin(t)[:, None, None] * two
    d = FINE["size"]
    u, v = (psi - np.roll(psi, 1, 1)) / d, -(psi - np.roll(psi, 1, 2)) / d
    scale = WIND["gust"] / np.sqrt((u**2 + v**2).mean() / 2)
    speed = rng.uniform(*WIND["mean"])
    way = np.radians(rng.uniform(-WIND["turn"], WIND["turn"]))
    return (u * scale + speed * np.cos(way)).astype("float32"), (v * scale + speed * np.sin(way)).astype("float32")


def on_boxes(u, v):
    """The mean wind through each wall of the boxes."""
    wall = lambda f: f[..., TIMES - 1 :: TIMES]
    a = wall(u).reshape(*u.shape[:-2], M, TIMES, M).mean(-2)
    b = jnp.swapaxes(wall(jnp.swapaxes(v, -1, -2)).reshape(*v.shape[:-2], M, TIMES, M).mean(-2), -1, -2)
    return a, b


def fine_step(c, u, v):
    """One step on the fine grid, x and then y. The gas on a wall is a straight line
    through the two cells beside the upwind one (Fromm), so the step is linear in c."""
    dt, d = FINE["step"], FINE["size"]
    for axis, flow in ((-1, u), (-2, v)):
        s = flow * dt / d
        n, b = up(c, axis), down(c, axis)
        ahead = c + (1 - jnp.abs(s)) * (n - b) / 4
        back = n - (1 - jnp.abs(s)) * (up(n, axis) - c) / 4
        flux = s * jnp.where(s > 0, ahead, back) - FINE["k"] * dt / d**2 * (n - c)
        c = c - (flux - down(flux, axis))
    return c


def fine_minute(c, u, v, q):
    """A minute on the fine grid, with a leak q [kg/m²/s] in boxes; then the rim."""
    source = cells(q) * FINE["step"]
    c, _ = jax.lax.scan(lambda a, _: (fine_step(a, u, v) + source, None), c, None, length=COARSE["steps"])
    return c * cells(KEEP)


@jax.jit
def truth(u, v, q):
    """The gas in boxes after each minute [minute, M, M], from clean air."""
    def one(c, w):
        c = fine_minute(c, *w, q)
        return c, boxes(c)

    return jax.lax.scan(one, jnp.zeros((N, N)), (u, v))[1]


@jax.jit
def footprints(u, v, sensors):
    """How the last reading of each sensor changes with the leak in each box [sensor, M, M],
    in s: the fine model run backwards."""
    last = lambda q: truth(u, v, q)[-1]
    _, pull = jax.vjp(last, jnp.zeros((M, M)))
    return jax.vmap(lambda w: pull(w)[0])(sensors)


def copy(step, winds, q):
    """Any model of a minute, `step(c, u, v, q)`, over all minutes."""
    def one(c, w):
        c = step(c, *w, q) * KEEP
        return c, c

    return jax.lax.scan(one, jnp.zeros((M, M)), winds)[1]


def coarse_minute(k, c, u, v, q):
    """The rival: the same scheme on the boxes, with a K for what they don't see. Two half
    steps, or the wind would cross a box in one."""
    dt, d = MINUTE / 2, BOX
    for _ in range(2):
        for axis, flow in ((-1, u), (-2, v)):
            s = flow * dt / d
            n, b = up(c, axis), down(c, axis)
            ahead, back = c + (1 - jnp.abs(s)) * (n - b) / 4, n - (1 - jnp.abs(s)) * (up(n, axis) - c) / 4
            flux = s * jnp.where(s > 0, ahead, back) - k * dt / d**2 * (n - c)
            c = c - (flux - down(flux, axis))
        c = c + q * dt
    return c
