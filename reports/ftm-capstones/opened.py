"""A whole scene that no chapter has looked at, with what `hunt.Scene` of chapter 13
has, and the filter's map of it."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
# chapter 13: the judge; 16: what a detector sees; 19: masks and winds; 20: fits
sys.path += [
    str(REPORTS / f"ftm-{name}")
    for name in (
        "learned-detectors",
        "advanced-filters",
        "mass-balance",
        "plume-inversion",
    )
]

from grounds import HUNT, look  # noqa: E402
from hunt import Fingerprint, Scene, side_lengths, weigh  # noqa: E402


CONFIG = read_settings(__file__)
HOUR = 3600.0


class Opened(Scene):
    """A scene of `data/`. Nothing is known about the gas in it, so every pixel that can
    be used counts as clean at first."""

    def __init__(self, name):
        with np.load(HERE / f"data/{name}.npz") as f:
            light = f["counts"] * f["step"].astype("float32")
            self.nm, self.grey = f["nm"], f["grey"]
            self.latitude, self.longitude = f["latitude"], f["longitude"]
            self.print = Fingerprint(
                self.nm,
                f["width"],
                float(f["sun"]),
                float(f["view"]),
                pressure=CONFIG["pressure"][name],
            )
            self.sees = (f["cloud"] == 0) & (light.min(-1) > CONFIG["darkest"])
        self.clean = self.sees.copy()
        self.pixel = side_lengths(self.latitude, self.longitude)
        self.ln = np.log(np.maximum(light, CONFIG["darkest"])).astype("float64")
        self.shape, self.bands = self.ln.shape[:2], self.ln.shape[2]
        self.faint, self.unit = self.print.faint(), self.print.unit
        self.size = float(np.sqrt(self.pixel[0] * self.pixel[1]))  # m
        self.kg = self.unit * self.size**2  # kg in a pixel that holds 1 ppm m
        self.square = float(self.clean.sum() * self.size**2 / 1e6)  # km2
        self.gas = np.geomspace(*HUNT["gas"][:2], HUNT["gas"][2])
        self.kept = np.log(self.print.kept(self.gas))

    def where(self, latitude, longitude):
        """The pixel at a place, and how far away its middle is   [m]."""
        away = np.hypot(
            self.latitude - latitude,
            (self.longitude - longitude) * np.cos(np.radians(latitude)),
        )
        at = np.unravel_index(away.argmin(), away.shape)
        return tuple(int(v) for v in at), float(away.min() * 111195)


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")
