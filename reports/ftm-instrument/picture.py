"""The picture of 10.2: a plume over a desert, then the blur, the pixels and the noise of a camera."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from plumax.gauss_plume import power_law_width, unit_column
from radtrax.instrument import GroundSamplingDistance, PointSpreadFunction
from satellites import COLUMN, HOUR
from satellites import CONFIG as SKY
from scipy.ndimage import zoom

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
STEP = CONFIG["step"]
NOISE = CONFIG["noise"] * 1e-3 * SKY["molar_mass"]  # kg/m2, of a pixel of CONFIG["pixel"]


def plume(shape, source, rate=CONFIG["leak"], wind=CONFIG["wind"], step=STEP):
    """The extra column of a steady leak on a grid of `step` metres, wind to the right, kg/m2. `source` in m from top and left."""
    y, x = [(np.arange(n) + 0.5) * step - s for n, s in zip(shape, source)]
    along, across = jnp.meshgrid(jnp.array(x), jnp.array(y))
    width = power_law_width(along, **CONFIG["plume"])
    return rate / HOUR / wind * unit_column(along, across, width, pixel_size=step)


def desert(shape):
    """The brightness of the ground over its mean, from Sentinel-2's 20 m to the fine grid."""
    light = np.load(HERE / "data/desert.npy")
    fine = zoom(light, read_settings(HERE / "fetch_desert.py")["pixel"] / STEP, order=1, mode="nearest", grid_mode=True)
    return jnp.array(fine[: shape[0], : shape[1]])


def blur(cube, wide, step=STEP):
    """Blur by a Gaussian `wide` metres across at half its height. The picture is first continued over its edges."""
    if wide <= 0:
        return cube
    half = int(np.ceil(1.5 * wide / step))
    camera = PointSpreadFunction.gaussian(wide / step, kernel_size=2 * half + 1)
    return camera.apply(jnp.pad(cube, ((half, half), (half, half), (0, 0)), mode="edge"))[half:-half, half:-half]


def pixels(cube, side, step=STEP):
    """The mean over pixels of `side` metres."""
    return GroundSamplingDistance(round(side / step)).apply(cube)


def light(ground, extra):
    """Two channels: one that methane takes light from, and one beside it that it leaves alone."""
    return jnp.stack([ground * jnp.exp(-CONFIG["loss"] * extra / COLUMN), ground], axis=-1)


def methane(cube):
    """The extra column that the two channels tell, kg/m2."""
    return -jnp.log(cube[..., 0] / cube[..., 1]) * COLUMN / CONFIG["loss"]
