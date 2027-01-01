"""Candidates as masks with their scene around them, for the pages that look at the
shape, the wind and the area: no light is needed for those, only the filter's map."""

import numpy as np
from candidates import Ground, Scene, beside, groups_of, line_for, look, read_settings


CONFIG = read_settings(__file__)
PLUMES = CONFIG["plumes"]  # scenes with published plumes


class Map:
    """The filter's map of a scene in noises, its published outlines and its finds."""

    def __init__(self, name, gas=None):
        self.name = name
        own = name in ("desert", "city", "farmland")
        self.scene = scene = Scene(name) if own else Ground(name)
        if own:
            scene.sees = np.ones(scene.shape, bool)
        self.mask, self.plumes = (
            beside()
            if name == "desert"
            else (getattr(scene, "mask", None), getattr(scene, "plumes", []))
        )
        if self.mask is None:
            self.mask = np.zeros(scene.shape, bool)
        self.empty = self.read()
        self.line = line_for(self.empty, scene.clean, CONFIG["falses"])

    def read(self, gas=None):
        """The map, learned again from the light with a map of gas in it."""
        scene = self.scene
        ln = scene.ln if gas is None else scene.ln + scene.darker(gas)
        return look(ln, scene)[0][0]

    def finds(self, z, line=None):
        """Groups of touching pixels above a line, each as a mask."""
        return groups_of(z > (line or self.line))

    def outlines(self):
        """The published plumes, each connected piece as a mask."""
        return groups_of(self.mask, CONFIG["least"])

    def false(self, masks):
        """The finds that touch nothing that we know to be gas."""
        known = self.mask | (~self.scene.clean & self.scene.sees)
        return [m for m in masks if not known[m].any()]


def sources(mask, plumes, near=CONFIG["near"]):
    """The published sources that lie in or beside a mask."""
    spots = np.argwhere(mask)
    return [
        p for p in plumes if np.hypot(*(spots - [p["row"], p["column"]]).T).min() < near
    ]
