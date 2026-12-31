"""A log-Gaussian Cox process on the land: features, and a smooth field on a triangle mesh."""

import jax
import numpy as np
import pyrox_lgm as lgm
from fires import CONFIG as SHARED, features
from scipy.spatial import Delaunay
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
NAMES = SHARED["features"]


def triangles(land, edge):
    """Corners every `edge` km over the land, and wider ones in the sea and over Spain.

    The outer ones keep the edge of the mesh, where the field is wrong, away from the fires.

    Returns:
        The corners   [km], and the three corners of each triangle.
    """
    far, wide = CONFIG["beyond"], CONFIG["wider"] * edge
    low, high = land.middle.min(0) - far, land.middle.max(0) + far

    def even(step):
        rows = np.arange(low[1], high[1], step * np.sqrt(3) / 2)
        places = np.concatenate(
            [
                np.column_stack(
                    [
                        np.arange(low[0], high[0], step) + (i % 2) * step / 2,
                        np.full(len(np.arange(low[0], high[0], step)), y),
                    ]
                )
                for i, y in enumerate(rows)
            ]
        )
        return places, land.tree.query(places)[0]

    inner, near = even(edge)
    outer, away = even(wide)
    corners = np.concatenate(
        [inner[near < edge], outer[(away >= edge + wide / 2) & (away < far)]]
    )
    faces = Delaunay(corners).simplices
    # corners in a line on the outer edge make triangles without an area
    a, b, c = corners[faces].transpose(1, 0, 2)
    area = (
        np.abs(
            np.cross(np.c_[b - a, np.zeros(len(a))], np.c_[c - a, np.zeros(len(a))])[
                :, 2
            ]
        )
        / 2
    )
    return corners, faces[area > CONFIG["thinnest"] * edge**2]


class Cox:
    """log rate = level + features + field, for the counts of the cells."""

    def __init__(self, land, edge=None, use=("features", "field")):
        self.land, self.use = land, use
        self.Z = features(land.table, land)[0]
        corners, faces = triangles(land, edge or CONFIG["edge"])
        reach, size = CONFIG["reach"], CONFIG["size"]
        self.field = lgm.SPDE(
            mesh=(corners, faces),
            name="field",
            prior=lgm.PCMatern(reach[0], reach[1], size[0], size[1], d=2),
        )
        self.nodes = len(corners)
        wide = SHARED["prior"]
        self.model = lgm.LGM(
            components=(self.field,) if "field" in use else (),
            fixed=lgm.FixedEffects(
                ("intercept", *(NAMES if "features" in use else ())),
                prior_precision=wide["slope"] ** -2,
            ),
            likelihood=lgm.Poisson(),
        )

    def rows(self, keep=slice(None), counts=None, part=1.0):
        """The data of some cells. `part` is the share of the fires that are counted.

        The offset holds the middle of the prior of the level, so the level itself is round zero.
        """
        out = dict(
            offset=np.log(self.land.area[keep] * part) + SHARED["prior"]["middle"],
            field=self.land.middle[keep],
        )
        out |= {name: self.Z[keep, k] for k, name in enumerate(NAMES)}
        return out if counts is None else out | dict(y=counts[keep])

    def fit(self, counts, keep=slice(None), part=1.0, **how):
        """The posterior by INLA."""
        start = np.log(CONFIG["start"])
        return lgm.inla(
            self.model,
            self.rows(keep, counts, part),
            theta_init=start,
            theta_tol=CONFIG["enough"],
            **({k: CONFIG[k] for k in ("strategy", "integration")} | how),
        )

    def log_rate(self, result, keep=None):
        """Mean and spread of the log rate   [1/km2 in a summer] in the cells of the fit, or in others."""
        if keep is None:
            # not result.linear_predictor, which cuts the tails when several points are averaged
            mean, var = (
                np.asarray(result.theta_weights @ v)
                for v in (
                    result.predictor_means,
                    result.predictor_variances + result.predictor_means**2,
                )
            )
            return mean - np.asarray(result.data["offset"]) + SHARED["prior"][
                "middle"
            ], np.sqrt(var - mean**2)
        data = self.rows(keep) | dict(
            offset=np.full(len(self.land.area[keep]), SHARED["prior"]["middle"])
        )
        mean, var = result.predict_moments(data)
        return np.asarray(mean), np.sqrt(np.asarray(var))

    def draws(self, result, key, many):
        """Rates in all cells, drawn from the posterior   [draw cell]."""
        latent = result.sample_latent(key, many)
        A = self.model.projector(self.rows())
        return np.exp(np.asarray(jax.vmap(A.mv)(latent)) + SHARED["prior"]["middle"])


def mean_rate(mean, sd):
    """The mean of a rate whose logarithm is normal."""
    return np.exp(mean + sd**2 / 2)


def passes(mean, sd, level):
    """The chance that a rate is above a level."""
    return norm.sf((np.log(level) - mean) / sd)
