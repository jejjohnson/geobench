"""Tutorial 15.2: the matched filter of chapter 12 as a retrieval with one gas, one step
and no guess, and what each of the three costs on a real desert."""

import jax
import jax.numpy as jnp
import numpy as np
from sky import HERE, Air, every, joint, retrieve, save, scene

from ground import Desert, learn, noise_of, score, without_levels
from scipy.linalg import eigh

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TARGET = read_settings(HERE.parent / "ftm-matched-filter/fit_target.py")


def weights(covariance, target):
    """The matched filter's weights: they read the target as 1."""
    w = np.linalg.solve(covariance, target)
    return w / (w @ target)


def in_the_state(noise, patterns, spread, target):
    """The gas of a retrieval whose state is the gas and how much of each pattern the
    ground has, as weights on ln(light), and how many of the patterns it finds itself."""
    K = np.c_[target, patterns] / noise[:, None]
    unsure = np.r_[0.0, 1 / spread**2]  # no guess for the gas
    S = np.linalg.inv(K.T @ K + np.diag(unsure))
    return (S @ K.T / noise)[0]


if __name__ == "__main__":
    d = Desert()
    rng = np.random.default_rng(CONFIG["seed"])
    ln, a = np.log(d.light), d.faint
    clean = ln[d.clean]
    mean, operator = learn(clean)
    covariance, middle = np.asarray(operator.as_matrix()), np.asarray(mean)
    filtered, sigma = score(ln, mean, operator, a)
    w = weights(covariance, a)
    square = d.pixel[0] * d.pixel[1] * d.print.unit

    # the same thing twice: the ground's patterns in the noise, or in the state
    noise = d.noise / np.median(d.light, (0, 1))  # of ln(light)
    size, patterns = eigh(covariance / noise / noise[:, None])
    size, patterns = size[::-1], patterns[:, ::-1]
    twins = []
    for n in CONFIG["patterns"]:
        spread = np.sqrt(np.maximum(size[:n] - 1, 0))
        G = patterns[:, :n] * noise[:, None]
        R = np.diag(noise**2) + (G * spread**2) @ G.T
        outside = weights(R, a)
        inside = in_the_state(noise, G, spread, a) if n else weights(R, a)
        loose = in_the_state(noise, G, CONFIG["flat"] * spread, a) if n else outside
        twins.append(
            dict(
                patterns=n,
                noise=noise_of(outside, covariance, a),
                flat=noise_of(loose, covariance, a),
                apart=float(np.abs(inside - outside).max() / np.abs(outside).max()),
                weights=outside.tolist(),
            )
        )

    # more steps, for stronger plumes
    data = scene(read_settings(HERE.parent / "ftm-matched-filter/ground.py")["scene"])
    air = Air(data)
    gas_only = lambda x: air(0.0, x[0]) - air(0.0, 0.0) + jnp.asarray(middle)
    root = jnp.asarray(np.linalg.inv(np.linalg.cholesky(covariance)))
    flat = jnp.array([CONFIG["flat_gas"] / 1e4])
    walk = lambda y: retrieve(
        gas_only, y, root, jnp.zeros(1), flat, CONFIG["steps"]
    )[0][:, 0]
    x = np.geomspace(*CONFIG["amounts"][:2], CONFIG["amounts"][2])
    strong = middle + np.log(d.print.kept(x))
    steps = 1e4 * np.asarray(jax.jit(jax.vmap(walk))(jnp.asarray(strong)))
    rich = filtered > CONFIG["rich"] * sigma
    taken = 1e4 * every(walk, ln[rich])
    still = 1e4 * every(walk, clean[:: CONFIG["every"]])

    # the full retrieval of 15.3: one pixel, its own water, its own ground, no scene
    flatten = lambda v: v.reshape(-1, v.shape[-1])
    variance = data.variance.values
    one = joint(air, read_settings(HERE / "sky.py")["full"]["terms"])
    r = every(one, flatten(ln), flatten(d.light / np.sqrt(variance)))
    state = r["x"]
    shape = ln.shape[:2]
    full = 1e4 * state[:, 1].reshape(shape)
    water = np.exp(state[:, 0]).reshape(shape)
    zero = float(np.median(full[d.clean]))
    levelled = {n: without_levels(v, d.clean) for n, v in
                (("filter", filtered), ("full", full))}
    both = {
        name: dict(
            scatter=float(v[d.clean].std()),
            levelled=float(levelled[name][d.clean].std()),
            middle=float(np.median(v[d.clean])),
            rich=float(levelled[name][rich].mean()),
        )
        for name, v in (("filter", filtered), ("full", full))
    }
    both["full"] |= dict(
        said=float(1e4 * np.median(r["sd"][:, 1])),
        data=float(np.median(r["data"][:, 1])),
        misfit=float(np.median(r["misfit"][d.clean.ravel()])),
        water=float(np.median(water[d.clean])),
        alike=float(np.corrcoef(levelled["filter"][rich], levelled["full"][rich])[0, 1]),
    )

    # the gas of four plumes
    line = filtered > TARGET["line"] * sigma
    up, down, west, east = TARGET["box"]
    masses = []
    for p in d.published:
        if p["name"] not in CONFIG["sources"]:
            continue
        near = np.zeros(shape, bool)
        row, column = p["row"], p["column"]
        near[max(row - up, 0) : row + down, max(column - west, 0) : column + east] = 1
        near &= line
        masses.append(
            dict(
                name=p["name"],
                published=p["mass"],
                pixels=int(near.sum()),
                filter=float(filtered[near].sum() * square),
                filter_levelled=float(levelled["filter"][near].sum() * square),
                full=float(levelled["full"][near].sum() * square),
            )
        )

    # a small scene: the filter has to learn the ground from few pixels
    few = []
    for n in CONFIG["pixels"]:
        found = []
        for _ in range(CONFIG["repeats"]):
            C = np.cov(clean[rng.choice(len(clean), n, replace=False)].T)
            found.append(noise_of(np.linalg.solve(C, a), covariance, a))
        few.append([float(v) for v in np.percentile(found, [10, 50, 90])])

    # gas everywhere: the filter has learned it as ground
    extra = np.log(d.print.kept([CONFIG["everywhere"]])[0])
    again, _ = score(ln + extra, *learn(clean + extra), a)
    far = every(
        one,
        clean[:: CONFIG["every"]] + extra,
        (d.light / np.sqrt(variance))[d.clean][:: CONFIG["every"]],
    )
    before = full[d.clean][:: CONFIG["every"]]
    everywhere = dict(
        filter=float((again - filtered)[d.clean].mean()),
        full=float((1e4 * far["x"][:, 1] - before).mean()),
    )

    save(
        "flat_prior",
        dict(
            nm=d.nm.tolist(),
            sigma=sigma,
            clean=int(d.clean.sum()),
            square=square,
            twins=twins,
            amounts=x.tolist(),
            steps=steps.T.tolist(),
            rich=dict(
                pixels=int(rich.sum()),
                mean=taken.mean(0).tolist(),
                top=taken.max(0).tolist(),
            ),
            still=still.std(0).tolist(),
            both=both,
            zero=zero,
            masses=masses,
            few=dict(pixels=CONFIG["pixels"], noise=few),
            everywhere=everywhere,
            maps=dict(
                filter=d.crop(filtered).round(0).tolist(),
                full=d.crop(full - zero).round(0).tolist(),
            ),
            published=d.published,
        ),
    )
