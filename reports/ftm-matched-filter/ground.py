"""The desert of chapter 12: its light, its plumes and the ground without them."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from radtrax.retrieval.matched_filter import (
    apply_image,
    estimate_cov_empirical,
    estimate_mean,
    score_std,
)
from scene import read_scene
from scipy.ndimage import binary_dilation, gaussian_filter, label
from target import HERE, Fingerprint

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def learn(pixels):
    """The mean and the covariance of a list of pixels, (pixels, channels)."""
    mean = estimate_mean(pixels[None])
    return mean, estimate_cov_empirical(pixels[None], mean)


def score(values, mean, covariance, target):
    """The matched filter's map in the units of the target, and the noise it expects."""
    out = apply_image(jnp.asarray(values), mean, covariance, jnp.asarray(target))
    return np.asarray(out), float(score_std(covariance, jnp.asarray(target)))


def noise_of(weights, covariance, target):
    """The noise of the score `weights @ (y - mean)` over ground with that covariance,
    scaled so that it reads the gas."""
    return float(np.sqrt(weights @ covariance @ weights) / abs(weights @ target))


def without_levels(values, clean):
    """A map or a cube less the median of its clean pixels in every detector column."""
    some = np.where(
        clean.reshape(clean.shape + (1,) * (values.ndim - 2)), values, np.nan
    )
    return values - np.nanmedian(some, axis=0)


class Desert:
    """The scene between two wavelengths.

    `light` is (row, column, channel), `faint` methane's fingerprint per ppm m, `clean`
    says which pixels have no plume.
    """

    def __init__(self):
        data = read_scene(CONFIG["scene"], *CONFIG["window"])
        self.light = data.radiance.values
        self.nm, self.width = data.wavelength.values, data.width.values
        self.noise = data.noise.values
        self.angles = [
            float(np.median(data[f"{of}_zenith"])) for of in ("sun", "sensor")
        ]
        self.print = Fingerprint(self.nm, self.width, *self.angles)
        self.faint = self.print.faint()
        self.published = []
        for plume in json.loads(data.attrs["plumes"]):
            east, north = plume["at"]
            apart = (data.latitude.values - north) ** 2 + (
                (data.longitude.values - east) * np.cos(np.deg2rad(north))
            ) ** 2
            row, column = np.unravel_index(apart.argmin(), apart.shape)
            self.published.append(
                {
                    "name": plume["plume_id"][-1],
                    "row": int(row),
                    "column": int(column),
                    "rate": plume["emission"],
                    "spread": plume["emission_uncertainty"],
                    "mass": plume["ime"],
                    "wind": plume["wind_speed_avg"],
                    "quality": plume["plume_quality"],
                }
            )
        self.clean = self.ground()
        turn = np.cos(np.deg2rad(data.latitude.values.mean()))
        step = lambda axis: float(
            np.median(
                np.hypot(
                    np.diff(data.latitude.values, axis=axis),
                    np.diff(data.longitude.values, axis=axis) * turn,
                )
            )
            * 111195
        )
        self.pixel = (step(0), step(1))  # m, along the flight and across

    def ground(self):
        """The pixels without a plume.

        A plume is what stands out in a blurred map of the filter and holds a published
        source; whatever else stands out stays in the ground.
        """
        rule, ln = CONFIG["plumes"], np.log(self.light)
        source = np.zeros(ln.shape[:2], bool)
        source[
            tuple(np.transpose([(p["row"], p["column"]) for p in self.published]))
        ] = True
        source = binary_dilation(source, np.ones((3, 3)), iterations=rule["near"])
        clean = ~source
        for _ in range(rule["passes"]):
            scores, _ = score(ln, *learn(ln[clean]), self.faint)
            scores = without_levels(scores, clean)
            rich = gaussian_filter(scores, rule["blur"])
            names, _ = label(rich > rule["above"] * scores[clean].std())
            plume = np.isin(names, np.setdiff1d(names[source], [0]))
            clean = ~binary_dilation(plume | source, iterations=rule["grow"])
        return clean

    def crop(self, values):
        """The piece of a map that the figures show."""
        rows, columns = CONFIG["crop"]["rows"], CONFIG["crop"]["columns"]
        return values[slice(*rows), slice(*columns)]


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, indent=1, allow_nan=False))


jax.config.update("jax_enable_x64", True)
