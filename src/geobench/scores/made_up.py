"""Made-up years of a front, and answers to them whose better one is known."""

from __future__ import annotations

import numpy as np

from geobench.kb.backends.numpy.fields import steepness
from geobench.scores import fronts
from geobench.scores.rules import Scores
from geobench.worlds.referees.front import FrontWorld


class MadeUpYears:
    """Pairs of answers to the same made-up years, scored as a rule reads them.

    Args:
        truth: The made-up truth, with the keys of `truth` in the comparison's config.
        cases: Every answer that will be asked for, so that there is room for its moves.
        quantile: The one the sharpness ratio compares.
    """

    def __init__(self, truth: dict, cases: list[dict], quantile: float) -> None:
        moves = [answer.get("move", 0) for answer in cases]
        shape = ["cells", "step", "front_width", "meander", "meander_length"]
        shape += ["eddies", "eddy_length"]
        self.world = FrontWorld(
            spare=max(moves), **{name: truth[name] for name in shape}
        )
        self.years = truth["years"]
        self.maps_per_year = truth["maps_per_year"]
        self.year_spread = truth["year_spread"]
        self.spacing = tuple(truth["spacing_km"])
        self.quantile = quantile
        # degrees on the equator that give the spacing, for the steepness
        cells = np.arange(truth["cells"], dtype=float)
        centred = cells - cells.mean()
        self.latitudes = centred * self.spacing[0] / fronts.KM_PER_DEGREE
        self.longitudes = centred * self.spacing[1] / fronts.KM_PER_DEGREE

    def _slopes(self, maps: np.ndarray) -> np.ndarray:
        return steepness(maps, self.latitudes, self.longitudes)

    def pair(
        self, first: dict, second: dict, rng: np.random.Generator
    ) -> tuple[Scores, Scores]:
        """The scores of two answers to one draw of the years."""
        maps = self.world.draw(self.years * self.maps_per_year, rng)
        truth = self.world.seen(maps)
        true_slopes = self._slopes(truth)
        # a hard year is hard for both
        hardness = np.exp(self.year_spread * rng.standard_normal(self.years))
        hardness = np.repeat(hardness, self.maps_per_year)
        scored = []
        for entry in (first, second):
            changes = {name: v for name, v in entry.items() if name != "noise"}
            noise = entry["noise"] * hardness
            answer = self.world.answer(maps, noise, rng, **changes)
            slopes = self._slopes(answer)
            errors = np.mean((answer - truth) ** 2, axis=(1, 2))
            by_year = errors.reshape(self.years, -1).mean(axis=1)
            scored.append(
                Scores(
                    float(errors.mean()),
                    tuple(by_year.tolist()),
                    fronts.front_displacement(slopes, true_slopes, self.spacing),
                    fronts.sharpness_ratio(slopes, true_slopes, self.quantile),
                )
            )
        return scored[0], scored[1]
