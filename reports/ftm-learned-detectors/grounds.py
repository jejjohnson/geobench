"""The scenes that the networks learn from: ground without gas that we know of, and four
scenes with published plumes."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-advanced-filters"))  # chapter 13: the judge

from hunt import CONFIG as HUNT  # noqa: E402
from hunt import Fingerprint, Scene, weigh  # noqa: E402


CONFIG = read_settings(__file__)
SCENES = read_settings(HERE / "fetch_grounds.py")["scenes"]


class Ground(Scene):
    """A scene of `ground/`, with what `hunt.Scene` has. `sees` are the pixels that
    can be used, `mask` the published plumes, and `clean` the ones without the others."""

    def __init__(self, name):
        with np.load(HERE / f"ground/{name}.npz") as f:
            light = f["counts"] * f["step"].astype("float32")
            self.nm, self.pixel = f["nm"], tuple(f["pixel"])
            self.print = Fingerprint(
                self.nm, f["width"], float(f["sun"]), float(f["view"])
            )
            cloud = f["cloud"] > 0
            self.mask = f["mask"] if "mask" in f else np.zeros(cloud.shape, bool)
            self.plumes = json.loads(str(f["plumes"])) if "plumes" in f else []
        if not SCENES[name].get("trust_clouds", True):
            cloud[:] = False
        self.sees = ~cloud & (light.min(-1) > CONFIG["darkest"])
        self.clean = self.sees & ~self.mask
        self.sees &= self.clean.sum(0) >= CONFIG["least"]
        self.clean &= self.sees
        self.ln = np.log(np.maximum(light, CONFIG["darkest"])).astype("float64")
        self.shape, self.bands = self.ln.shape[:2], self.ln.shape[2]
        self.faint, self.unit = self.print.faint(), self.print.unit
        self.size = float(np.sqrt(self.pixel[0] * self.pixel[1]))
        self.square = float(self.clean.sum() * self.size**2 / 1e6)
        self.gas = np.geomspace(*HUNT["gas"][:2], HUNT["gas"][2])
        self.kept = np.log(self.print.kept(self.gas))


def look(ln, scene):
    """What a network sees of a scene, (3, row, column): how much a pixel looks like
    methane, in noises; how strange it is; and how bright. All of it is learned from the
    scene's clean pixels, as the filter of chapter 13 is, with any new leak in them."""
    clean = scene.clean
    count = np.maximum(clean.sum(0), 1)[:, None]
    flat = ln - np.where(clean[..., None], ln, 0).sum(0) / count
    pixels = flat[clean]
    covariance = np.cov(pixels.T)
    weights, noise = weigh(covariance, scene.faint)
    left = (flat - pixels.mean(0)).reshape(-1, scene.bands)
    score = left @ weights / noise
    root = np.linalg.cholesky(np.linalg.inv(covariance))
    far = ((left @ root) ** 2).sum(1) / scene.bands
    bright = ln.mean(-1)
    bright = (bright - bright[clean].mean()) / bright[clean].std()
    out = np.stack(
        [
            score.reshape(scene.shape),
            np.log(far).reshape(scene.shape),
            bright,
        ]
    )
    return np.where(getattr(scene, "sees", True), out, 0).astype("float32"), noise
