"""What the three pages of chapter 15 share: the light of a pixel as a formula of the
gas, the water and the ground, and the retrieval that turns it around."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / r) for r in ("ftm-matched-filter", "ftm-full-light")]

from argminax.curvature import gauss_newton  # noqa: E402
from argminax.diagnose import averaging_kernel  # noqa: E402

from air import GASES, kilograms, opacity  # noqa: E402
from continuum import continuum  # noqa: E402
from numpy.polynomial import chebyshev, legendre  # noqa: E402
from scene import read_scene  # noqa: E402
from target import Fingerprint  # noqa: E402

from geobench.tutorials.settings import read_settings  # noqa: E402


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


def scene(name):
    """A scene in methane's window, with the variance of each number of its light."""
    data = read_scene(name, *CONFIG["window"])
    data["variance"] = data.radiance * data.noise_slope + data.noise_start
    return data


def angles(data):
    """The Sun and the satellite, degrees from straight up, in the middle of a scene."""
    return [float(np.median(data[f"{of}_zenith"])) for of in ("sun", "sensor")]


def shapes(nm, terms):
    """Smooth shapes of the ground, a column each: flat, tilted, bent and so on."""
    u = (2 * nm - nm[0] - nm[-1]) / (nm[-1] - nm[0])
    return legendre.legvander(u, terms - 1)


class Air:
    """ln(light) of each channel over white ground, from the light model of chapter 9.

    The model runs on a grid of water and gas, and a polynomial goes through its answers:
    so one pixel costs a few sums, and JAX has its slopes. `water` is times the water of
    the standard atmosphere, `gas` methane at the ground, 10,000 ppm m.
    """

    def __init__(self, data):
        rule = CONFIG["table"]
        self.nm = data.wavelength.values
        self.print = Fingerprint(self.nm, data.width.values, *angles(data))
        self.ends = np.log(rule["water"]), np.array(rule["gas"]) / 1e4
        self.orders = rule["orders"]
        nodes = [chebyshev.chebpts1(n + rule["spare"]) for n in self.orders]
        check = [np.linspace(-1, 1, n) for n in rule["check"]]
        truth = self.run(nodes)
        rows = np.stack(self.products(*np.meshgrid(*nodes, indexing="ij"), np), -1)
        flat = lambda v: v.reshape(-1, v.shape[-1])
        self.table = np.linalg.lstsq(flat(rows), flat(truth), rcond=None)[0]
        rows = np.stack(self.products(*np.meshgrid(*check, indexing="ij"), np), -1)
        self.error = float(np.abs(rows @ self.table - self.run(check)).max())

    def run(self, places):
        """The full model where the grid has its points, (water, gas, channels)."""
        f = self.print
        water, gas = (
            a + (b - a) * (p + 1) / 2
            for (a, b), p in zip(self.ends, places, strict=True)
        )
        nu = np.asarray(f.table.nu_cm)
        depth = {
            g: np.asarray(opacity("long", [g])(f.air)).sum(0) for g in GASES["long"]
        }
        alone = np.asarray(opacity("long", ["CH4"])(f.air))[0]
        k = alone / kilograms(f.air)[0] * f.unit * 1e4
        rest = sum(d for g, d in depth.items() if g != "H2O")
        between = np.asarray(continuum(nu, f.air)).sum(0)
        out = []
        for w in np.exp(water):
            wet = f.air.with_vmr("H2O", w * f.air.vmr["H2O"])
            # the continuum of the standard water is in `f.sunlight` already
            extra = np.asarray(continuum(nu, wet)).sum(0) - between
            light = f.sunlight * np.exp(-f.path * (rest + w * depth["H2O"] + extra))
            out.append([np.log(f.bands(light * np.exp(-f.path * k * x))) for x in gas])
        return np.array(out)

    def products(self, u, v, xp):
        """Products of Chebyshev polynomials at two places between -1 and 1."""
        rows = []
        for w, order in zip((u, v), self.orders, strict=True):
            row = [xp.ones_like(w), w]
            while len(row) <= order:
                row.append(2 * w * row[-1] - row[-2])
            rows.append(row)
        return [a * b for a in rows[0] for b in rows[1]]

    def __call__(self, water_log, gas):
        """ln(light) at ln(water) and gas, (channels,)."""
        u, v = (
            2 * (x - a) / (b - a) - 1
            for x, (a, b) in zip((water_log, gas), self.ends, strict=True)
        )
        return jnp.stack(self.products(u, v, jnp)) @ jnp.asarray(self.table)


def retrieve(model, y, weight, guess, width, steps):
    """The best explanation of one pixel: Gauss and Newton's steps on the cost
    ½‖W(y − F(x))‖² + ½‖S_a^(-1/2)(x − guess)‖².

    `weight` is W = R^(-1/2), a number for each channel or a matrix. `width` is the
    standard deviation of each part of the guess, or the whole S_a. Returns every step,
    the covariance of the answer, and its averaging kernel.
    """
    lean = (lambda v: weight @ v) if weight.ndim == 2 else (lambda v: weight * v)
    if width.ndim == 1:
        loose, prior = lambda v: v / width, lx.DiagonalLinearOperator(width**2)
    else:
        root = jnp.linalg.inv(jnp.linalg.cholesky(width))
        loose, prior = lambda v: root @ v, lx.MatrixLinearOperator(width)
    parts = lambda x, _=None: (lean(y - model(x)), loose(x - guess))
    cost = lambda x: 0.5 * sum((r**2).sum() for r in parts(x))

    def step(x, _):
        x = x - gauss_newton(parts, x).covariance().mv(jax.grad(cost)(x))
        return x, x

    x, walk = jax.lax.scan(step, guess, None, length=steps)
    posterior = gauss_newton(parts, x)
    kernel = averaging_kernel(posterior, prior).as_matrix()
    return walk, posterior.covariance().as_matrix(), kernel


def joint(air, terms, water=True):
    """The retrieval of one pixel from its ln(light) and W, with the water in the state
    or not, the gas, and `terms` shapes of the ground. The state is in that order."""
    rule = CONFIG["full"]["guess"]
    G, first = jnp.asarray(shapes(air.nm, terms)), int(water)
    model = lambda x: air(x[0] if water else 0.0, x[first]) + G @ x[first + 1 :]
    guess = jnp.zeros(first + 1 + terms)
    width = jnp.r_[
        jnp.full(first, rule["water"]),
        rule["gas"] / 1e4,
        jnp.full(terms, rule["ground"]),
    ]

    def one(y, w):
        start = guess.at[first + 1].set((y - model(guess)).mean())
        x, S, A = retrieve(model, y, w, start, width, CONFIG["full"]["steps"])
        left = y - model(x[-1])
        sd = jnp.sqrt(jnp.diag(S))
        return dict(
            x=x[-1],
            sd=sd,
            data=jnp.diag(A),
            alike=S / sd / sd[:, None],
            left=left,
            misfit=((w * left) ** 2).sum() / (len(y) - len(guess)),
        )

    return one


def every(one, *values):
    """`one` for every pixel, a few thousand at a time."""
    run = jax.jit(
        lambda *v: jax.lax.map(lambda a: one(*a), v, batch_size=CONFIG["batch"])
    )
    return jax.tree.map(np.asarray, run(*map(jnp.asarray, values)))


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, indent=1, allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text)
