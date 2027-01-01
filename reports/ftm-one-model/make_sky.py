"""Writes `fits/sky.npz`: the desert scene as light, the scatter of its ground, and what
methane does to the light in each channel; once as we believe it and twice wrongly."""

import sys

import numpy as np
from sky import HERE, REPORTS

from geobench.tutorials.settings import read_settings


# chapters 12 and 13: the light model and the scene
sys.path += [str(REPORTS / f"ftm-{r}") for r in ("matched-filter", "advanced-filters")]

from ground import Desert
from hunt import Scene, even
from target import Fingerprint


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    scene, desert = Scene("desert"), Desert()
    cube = even(scene.ln, scene.clean)
    pixels = cube[scene.clean]
    # the torn plumes of this chapter hold more gas in places than a scene of chapter 13
    gas = np.r_[scene.gas, np.geomspace(scene.gas[-1], *CONFIG["more"])[1:]]  # ppm m
    off = Fingerprint(desert.nm + CONFIG["shift"], desert.width, *desert.angles)
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/sky.npz",
        cube=(cube - pixels.mean(0)).astype("float32"),
        clean=scene.clean,
        # W with W C Wᵀ = I, for the covariance C of the ground
        whiten=np.linalg.cholesky(np.linalg.inv(np.cov(pixels.T))).T,
        faint=scene.faint,  # of ln(light), per ppm m
        gas=gas,  # and ln of the share of the light that it leaves
        kept=np.log(scene.print.kept(gas)),
        shift=np.log(off.kept(gas)),
        strong=np.log(scene.print.kept(gas * CONFIG["stronger"])),
        nm=scene.nm,
        unit=scene.unit,  # kg m-2 in 1 ppm m
        size=scene.size,  # m
    )
