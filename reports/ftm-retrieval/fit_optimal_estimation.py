"""Tutorial 15.1: one pixel, a guess about its air, and the best compromise between the
two: how far to walk, how sure to be, and how much of the answer is the guess."""

import jax
import jax.numpy as jnp
import numpy as np
from sky import Air, retrieve, save, scene, shapes

from air import Bands, kilograms, opacity
from argminax.curvature import gauss_newton
from argminax.diagnose import averaging_kernel
import lineax as lx
from radtrax.atmosphere import ATM_TO_PA
from radtrax.retrieval.var3d import run_gauss_newton

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def layers(air, sunlight, path, table, settings):
    """How the methane of each layer moves the channels of two instruments, and what
    they say about it."""
    edges = np.array(settings["edges"], float)
    foot = (np.asarray(air.z_m) - np.asarray(air.dz_m) / 2) / 1e3
    # 50 m of slack: the layers of chapter 9 end a few metres off the round heights
    part = np.searchsorted(edges, foot + 0.05, side="right") - 1
    mass = np.bincount(part, kilograms(air))
    share = mass / mass.sum()
    middle = np.bincount(part, kilograms(air) * np.asarray(air.p_pa)) / mass / ATM_TO_PA
    depth = np.asarray(opacity("long", ["CH4"])(air))
    depth = np.stack([depth[part == k].sum(0) for k in range(len(edges))])
    light = sunlight * np.exp(-path * np.asarray(table(air)).sum(0))
    fine = settings["fine"]
    centres = np.arange(fine["from"], fine["to"] + fine["step"] / 2, fine["step"])
    sharp = Bands(
        table.nu_cm, [{"centre": c, "width": fine["width"]} for c in centres]
    )
    ways = {
        "broad": (broad.print.bands, broad.nm, noise),
        "fine": (sharp, centres, np.full(len(centres), fine["noise"])),
    }
    apart = np.abs(middle[:, None] - middle)
    out = {}
    for name, (bands, nm, error) in ways.items():
        seen = bands(light)
        slope = -path * bands(light * depth).T / seen[:, None]  # (B, L), of ln(light)
        K = np.c_[slope, shapes(nm, CONFIG["terms"])] / error[:, None]
        entry = {}
        for width in settings["widths"]:
            S_a = np.zeros((K.shape[1],) * 2)
            n = len(edges)
            S_a[:n, :n] = width**2 * np.exp(-apart / settings["guess"]["reach"])
            S_a[n:, n:] = np.eye(CONFIG["terms"]) * CONFIG["wide"]["ground"] ** 2
            S = np.linalg.inv(K.T @ K + np.linalg.inv(S_a))
            A = (S @ K.T @ K)[:n, :n]
            entry[str(width)] = dict(
                kernel=A.tolist(),
                freedom=float(np.trace(A)),
                column=(share @ A / share).tolist(),
                before=float(np.sqrt(share @ S_a[:n, :n] @ share)),
                after=float(np.sqrt(share @ S[:n, :n] @ share)),
                each=np.sqrt(np.diag(S)[:n]).tolist(),
            )
        out[name] = entry
    return dict(
        edges=edges.tolist(),
        share=share.tolist(),
        pressure=middle.tolist(),
        instruments=out,
    )


if __name__ == "__main__":
    data = scene(CONFIG["scene"])
    broad = Air(data)
    typical = np.median(data.radiance.values, (0, 1))
    noise = data.noise.values / typical  # of ln(light)
    G = shapes(broad.nm, CONFIG["terms"])
    soil = np.linalg.lstsq(
        G / noise[:, None],
        (np.log(typical) - np.asarray(broad(0.0, 0.0))) / noise,
        rcond=None,
    )[0]  # the desert's brightness, tilt and bend
    model = lambda x: broad(0.0, x[0]) + jnp.asarray(G) @ x[1:]
    guess = jnp.r_[0.0, soil[0], jnp.zeros(CONFIG["terms"] - 1)]
    wide = jnp.r_[
        CONFIG["wide"]["gas"] / 1e4, jnp.full(CONFIG["terms"], CONFIG["wide"]["ground"])
    ]
    weight = jnp.asarray(1 / noise)
    column = float(kilograms(broad.print.air).sum() / broad.print.unit)  # ppm m
    s = CONFIG["tight"] * column
    tight = wide.at[0].set(s / 1e4)
    rng = np.random.default_rng(CONFIG["seed"])
    true = lambda gas: model(jnp.r_[gas / 1e4, soil])

    # a strong plume, step by step, and the same with radtrax
    y = true(CONFIG["strong"]) + noise * rng.normal(size=len(noise))
    walk, spread, kernel = retrieve(model, y, weight, guess, wide, CONFIG["steps"])
    parts = lambda x: (weight * (y - model(x)), (x - guess) / wide)
    library = run_gauss_newton(
        residual_fn=lambda x: jnp.concatenate(parts(x)), initial_state=guess
    )
    laplace = gauss_newton(lambda x, _: parts(x), jnp.asarray(library.state))
    A = averaging_kernel(laplace, lx.DiagonalLinearOperator(wide**2)).as_matrix()
    agree = dict(
        answer=float(1e4 * abs(library.state[0] - walk[-1, 0])),
        kernel=float(np.abs(np.asarray(A) - np.asarray(kernel)).max()),
    )
    cost = lambda x: float(0.5 * sum((r**2).sum() for r in parts(x)))
    places = [guess, *walk]
    bare = np.asarray(true(0.0))
    steps = dict(
        gas=[float(1e4 * x[0]) for x in places],
        cost=[cost(x) for x in places],
        share=[(np.exp(np.asarray(model(x)) - bare)).tolist() for x in places],
        seen=np.exp(np.asarray(y) - bare).tolist(),
        sd=float(1e4 * jnp.sqrt(spread[0, 0])),
    )

    # the two guesses on many made-up pixels
    h = CONFIG["honest"]

    def read(width):
        return jax.jit(
            jax.vmap(
                lambda v: (lambda w, S, A: (w[-1, 0], jnp.sqrt(S[0, 0]), A[0, 0]))(
                    *retrieve(model, v, weight, guess, width, CONFIG["steps"])
                )
            )
        )

    table, shown = [], {}
    for gas in h["plumes"]:
        many = np.asarray(true(gas)) + noise * rng.normal(size=(h["pixels"], len(noise)))
        row = dict(gas=gas)
        for name, width in (("tight", tight), ("wide", wide)):
            x, sd, a = (np.asarray(v) for v in read(width)(jnp.asarray(many)))
            row[name] = dict(
                mean=float(1e4 * x.mean()),
                scatter=float(1e4 * x.std()),
                sd=float(1e4 * sd.mean()),
                data=float(a.mean()),
                inside=float((np.abs(x - gas / 1e4) < sd).mean()),
            )
            if gas == h["plume"]:
                shown[name] = (1e4 * x[: h["shown"]]).tolist()
        table.append(row)
    # clean air as the tight guess has it: every pixel with its own small amount
    few = rng.normal(size=h["pixels"]) * s / 1e4
    many = np.asarray(jax.vmap(lambda g: true(1e4 * g))(jnp.asarray(few)))
    many = many + noise * rng.normal(size=many.shape)
    x, sd, _ = (np.asarray(v) for v in read(tight)(jnp.asarray(many)))
    w, sd_w, _ = (np.asarray(v) for v in read(wide)(jnp.asarray(many)))
    clean = dict(
        inside=float((np.abs(x - few) < sd).mean()),
        error=float(1e4 * (x - few).std()),
        error_wide=float(1e4 * (w - few).std()),
    )

    f = broad.print
    save(
        "optimal_estimation",
        dict(
            nm=broad.nm.tolist(),
            noise=noise.tolist(),
            path=f.path,
            column=column,
            tight=s,
            table_error=broad.error,
            agree=agree,
            steps=steps,
            honest=table,
            clean=clean,
            shown=shown,
            layers=layers(f.air, f.sunlight, f.path, f.table, CONFIG["layers"]),
        ),
    )
