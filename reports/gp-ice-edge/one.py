"""One map in detail: what the models say on a grid and along a section, and the two layers of a stack.

pixi run dvc repro reports/gp-ice-edge/dvc.yaml:one
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from model import CONFIG as MODEL
from model import HERE, cells, fit, readings
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.special import ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def quantile(said, q):
    """The q-quantile of each reading, from its mixture of normals."""
    mean, var, share = said
    below = lambda y, n: np.exp(share) @ ndtr((y - mean[:, n]) / np.sqrt(var[:, n])) - q
    return np.array([brentq(below, -50, 50, args=(n,)) for n in range(mean.shape[1])])


if __name__ == "__main__":
    x, ice, *_ = readings(CONFIG["day"], CONFIG["readings"])
    side = (np.arange(CONFIG["cells"]) + 0.5) / CONFIG["cells"] * 2 * MODEL[
        "half"
    ] - MODEL["half"]
    grid = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2)
    start, end = map(np.array, CONFIG["line"])
    line = start + np.linspace(0, 1, CONFIG["along"])[:, None] * (end - start)
    places, truth, _ = cells(CONFIG["day"])
    kept = dict(x=x, ice=ice, side=side)
    for name, at in (("grid", grid), ("line", line)):
        far, near = cKDTree(places).query(at)
        kept[f"{name}_truth"] = np.where(
            far < CONFIG["near"], truth[near], np.nan
        )  # nan on land
    for name in CONFIG["models"]:
        (predict, bound, rest), middle, spread = fit(name, x, ice)
        said = predict(grid)
        kept[f"{name}_grid"] = middle + spread * np.exp(said[2]) @ said[0]
        said = predict(line)
        kept[f"{name}_line"] = middle + spread * np.stack(
            [np.exp(said[2]) @ said[0], quantile(said, 0.05), quantile(said, 0.95)]
        )
        print(name, round(bound, 3), flush=True)
        if (
            len(name) == 2
        ):  # a stack of two: the hidden number of each place, and the curve that turns it into ice
            first, second = rest["deep"].layers
            layer = eqx.filter_jit(lambda layer, at: layer(at))
            hidden = {
                where: [np.asarray(a[:, 0]) for a in layer(first, jnp.asarray(at))]
                for where, at in (("grid", grid), ("line", line), ("x", x))
            }
            up = np.sign(
                np.corrcoef(hidden["x"][0], ice)[0, 1]
            )  # more ice for a larger number
            for where, (mean, var) in hidden.items():
                kept[f"{name}_hidden_{where}"] = np.stack(
                    [up * mean, np.sqrt(np.maximum(var, 0))]
                )
            low, high = np.min(up * hidden["grid"][0]), np.max(up * hidden["grid"][0])
            h = np.linspace(low - 0.2, high + 0.2, CONFIG["along"])
            mean, var = (
                np.asarray(a[:, 0]) for a in layer(second, jnp.asarray(up * h)[:, None])
            )
            kept[f"{name}_curve"] = np.stack(
                [h, middle + spread * mean, spread * np.sqrt(var)]
            )
            kept[f"{name}_noise"] = spread * np.sqrt(rest["noise"])
            if name == "pp":
                kept["second"] = [
                    float(second.prior.kernel.lengthscale[0]),
                    float(second.prior.kernel.variance),
                    rest["noise"],
                    middle,
                    spread,
                ]  # length and variance of its kernel, noise, and the scaling of the readings
    np.savez_compressed(
        HERE / "fits/one.npz", **{k: np.asarray(v, np.float32) for k, v in kept.items()}
    )
