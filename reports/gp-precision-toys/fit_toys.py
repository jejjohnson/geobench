"""Precision-form GPs on real data, against the average of the 12 nearest readings.

    python fit_toys.py <case> [split ...]       # a key of CASES; splits: all, random, blocks

Every fit is saved in fits/<case>.<split>.<fold>.npz as soon as it is done, and a saved
fit is never run again: delete its file to redo it. `saved_fits.py` predicts from the files
with numpy and scipy alone. The split "all" is one fit to every reading, for the maps.

Needs pyrox-lgm and pandas. The latent field is a Matérn field with ν = 1 on a regular
lattice (`SPDE(grid=...)`), read at the points by bilinear interpolation. The hottest reading
has a second field, which multiplies the height of the station. The kernel is the best
single one (empirical Bayes): no fit here averages over kernels.
"""

import sys
import time
from pathlib import Path

import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
import pyrox_lgm as lgm
from numpyro.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    SigmoidTransform,
)
from pyrox_lgm._assembly import full_coo
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import expit, logsumexp


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
FITS = HERE / "fits"
LOG = ExpTransform()
EDGE = 0.02
BOUNDED = ComposeTransform(
    [SigmoidTransform(), AffineTransform(-0.5, 0.49)]
)  # (-0.5, -0.01)


class GEVDensity(eqx.Module):
    """log p(y | η) of one reading; a module, so that the search can train scale and shape."""

    scale: jax.Array
    shape: jax.Array

    def __call__(self, eta, y):
        inside = 1.0 + self.shape * (y - eta) / self.scale
        # `inside` is zero at the upper limit, past which the density is zero and has no
        # slope. Below EDGE the logarithm goes on as its parabola, so that the log density
        # stays concave and Newton can start with readings past the limit.
        safe = jnp.maximum(inside, EDGE)
        t = jnp.log(safe) + (inside - safe) / EDGE - 0.5 * ((inside - safe) / EDGE) ** 2
        return (
            -jnp.log(self.scale)
            - (1.0 + 1.0 / self.shape) * t
            - jnp.exp(-t / self.shape)
        )


class GEV(lgm.AbstractObservation):
    """y ~ GEV(η, scale, shape), one scale and one shape for all; −0.5 < shape < −0.01."""

    name: str = eqx.field(static=True, default="lik")

    def theta_spec(self):
        shape = dist.TransformedDistribution(dist.Normal(0.0, 1.0), BOUNDED)
        return {"scale": (dist.LogNormal(0.5, 1.0), LOG), "shape": (shape, BOUNDED)}

    def build(self, y, theta, data):
        return gaussx_infer.CallableLikelihood(
            GEVDensity(theta["scale"], theta["shape"]), y
        )

    def site_distribution(self, eta, theta, data):
        raise NotImplementedError


class SlopeSPDE(lgm.SPDE):
    """A field that multiplies a covariate: points are (east, north, covariate)."""

    def project_points(self, points):
        points = np.asarray(points)
        a = super().project_points(points[:, :2])
        rows, cols, values = full_coo(a)
        return gaussx_linalg.SparseOperator.from_coo(
            rows, cols, values * points[rows, 2], (len(points), self.n_nodes)
        )


def permian():
    table = pd.read_csv(HERE / "data/permian_sources_5km.csv")
    return table, table["sources"].to_numpy(float), None


def us_hottest():
    table = pd.read_csv(HERE / "data/us_hottest_2017.csv")
    return (
        table,
        table["hottest_c"].to_numpy(float),
        {"height": table["height_m"].to_numpy() / 1000},
    )


def us_faults(with_failed):
    def read():
        table = pd.read_csv(HERE / "data/us_faults_20170115.csv")
        table = table[table["failed"] <= with_failed].reset_index(drop=True)
        return (
            table,
            table["high_c"].to_numpy(float),
            {"height": table["height_m"].to_numpy() / 1000},
        )

    return read


def us_heavy():
    table = pd.read_csv(HERE / "data/us_heavy_days_2017.csv")
    return table, table["heavy_days"].to_numpy(float), None


def us_wet():
    table = pd.read_csv(HERE / "data/us_wet_day.csv")
    return table, table["wet"].to_numpy(float), None


def sea(name, lowest_quality):
    def read():
        table = pd.read_csv(HERE / f"data/{name}.csv.gz")
        table = table[table["quality"] >= lowest_quality].reset_index(drop=True)
        return table, table["sst_c"].to_numpy(float), None

    return read


# data, likelihood, spacing of the lattice [km], margin [km], side of the hidden squares [km],
# first guess of the range [km] and sd, unit
CASES = {
    "sst_gaussian": (
        sea("sst_clearest_pass", 4),
        lgm.Gaussian(),
        10,
        150,
        None,
        200,
        3.0,
    ),
    "sst_good_only": (
        sea("sst_doubtful_pass", 4),
        lgm.Gaussian(),
        10,
        150,
        None,
        200,
        3.0,
    ),
    "sst_all_gaussian": (
        sea("sst_doubtful_pass", 2),
        lgm.Gaussian(),
        10,
        150,
        None,
        200,
        3.0,
    ),
    "sst_cloudy_gaussian": (
        sea("sst_doubtful_pass", 1),
        lgm.Gaussian(),
        10,
        150,
        None,
        200,
        3.0,
    ),
    "wet_bernoulli": (us_wet, lgm.Bernoulli(), 50, 300, 200, 400, 3.0),
    "sources_poisson": (permian, lgm.Poisson(), 5, 40, 25, 40, 1.0),
    "heavy_poisson": (us_heavy, lgm.Poisson(), 50, 300, 200, 400, 1.0),
    "heavy_negbin": (us_heavy, lgm.NegativeBinomial(), 50, 300, 200, 400, 1.0),
    "hottest_onefield": (us_hottest, lgm.Gaussian(), 40, 300, 200, 500, 3.0),
    "hottest_gaussian": (us_hottest, lgm.Gaussian(), 60, 300, 200, 400, 3.0),
    "faults_gaussian": (us_faults(1), lgm.Gaussian(), 60, 300, None, 400, 3.0),
    "faults_good_only": (us_faults(0), lgm.Gaussian(), 60, 300, None, 400, 3.0),
    "hottest_gev": (us_hottest, GEV(), 60, 300, 200, 400, 3.0),
}
case = sys.argv[1]
read, likelihood, spacing, margin, side, range0, sd0 = CASES[case]
table, y, covariates = read()
place = table[["east_km", "north_km"]].to_numpy()  # km
covariates = covariates or {}
COUNT, LABEL = case.startswith(("sources", "heavy")), case == "wet_bernoulli"
KIND = {
    "sst_good_only": "gaussian",
    "faults_good_only": "gaussian",
    "hottest_onefield": "gaussian",
}.get(case, case.split("_")[-1])
SLOPE = case.startswith("faults") or case in ("hottest_gaussian", "hottest_gev")
corner = place.min(0) - margin
shape = tuple(np.ceil((place.max(0) + margin - corner) / spacing).astype(int) + 1)
CENTRE = 0.0 if LABEL else (np.log(y.mean()) if COUNT else y.mean())
field = lgm.SPDE(
    grid=shape,
    spacing=spacing,
    name="field",
    # P(range < half the guess) = 0.05, P(sd > three times the guess) = 0.05
    prior=lgm.PCMatern(range0 / 2, 0.05, 3 * sd0, 0.05, d=2),
)
# No `FixedEffects`: one of them makes each evidence hundreds of times slower in pyrox-lgm at
# this size (see the report). The mean is an offset instead: a constant, or a line in height.
slope = SlopeSPDE(
    grid=shape,
    spacing=spacing,
    name="slope",
    prior=lgm.PCMatern(range0 / 2, 0.05, 15.0, 0.05, d=2),  # °C per km
)
model = lgm.LGM((field, slope) if SLOPE else (field,), likelihood=likelihood)
KEYS = list(model.theta_spec())


def start():
    """The first guess, in the unconstrained coordinates of the search."""
    guess = {
        "field.range_sigma": [range0, sd0],
        "slope.range_sigma": [range0, 4.0],
        "lik.prec": 4.0,
        "lik.size": 3.0,
        "lik.scale": 1.8,
        "lik.shape": -0.2,
    }
    out = [
        np.ravel(model.theta_spec()[k][1].inv(jnp.asarray(guess[k], float)))
        for k in KEYS
    ]
    return np.concatenate(out)


def mean_line(train):
    """Level and slope of the mean: least squares in height, or the centre and zero."""
    if "height" not in covariates:
        return np.array([CENTRE, 0.0])
    return np.polyfit(covariates["height"][train], y[train], 1)[::-1]


def design(at, height, line):
    """What pyrox-lgm needs to know of points: where they are, and the known mean there."""
    data = {"field": at - corner, "offset": line[0] + line[1] * height}
    if SLOPE:
        data["slope"] = np.column_stack([at - corner, height])
    return data


def rows(of, line):
    return design(place[of], covariates.get("height", np.zeros(len(y)))[of], line)


def search(data):
    """The mode of the settings, by bounded L-BFGS that treats a failed inner fit as a wall.

    `inla` searches by itself, but with the GEV one trial step to wild settings stops it.
    """
    projector = model.projector(data)
    climb = eqx.filter_jit(
        jax.value_and_grad(
            lambda u: -model.log_posterior_theta(u, data, projector=projector)
        )
    )

    def objective(u):
        try:
            value, slope = (np.asarray(v, float) for v in climb(jnp.asarray(u)))
        except Exception:
            return 1e7, np.zeros_like(u)
        good = np.isfinite(value) and np.isfinite(slope).all()
        return (float(value), slope) if good else (1e7, np.zeros_like(u))

    begin = start()
    near = [(u - 2.5, u + 2.5) for u in begin]
    found = minimize(
        objective,
        begin,
        jac=True,
        method="L-BFGS-B",
        bounds=near,
        options=dict(maxiter=40, ftol=1e-7),
    )
    if found.fun >= 1e7:
        raise RuntimeError("no settings gave a fit")
    return found.x


def saved_fit(split, fold, train, test):
    """The fit for one fold: read from its file, or run and written there."""
    path = FITS / f"{case}.{split}.{fold}.npz"
    if not path.exists():
        began = time.time()
        line = mean_line(train)
        data = {"y": y[train], **rows(train, line)}
        found = lgm.inla(
            model,
            data,
            strategy="gaussian",
            integration="eb",
            theta_init=search(data) if KIND == "gev" else start(),
            theta_tol=1e3 if KIND == "gev" else 1e-2,
            max_newton=60,
        )
        searched = time.time() - began
        theta = {k: np.asarray(found.hyperpar[k].mean) for k in KEYS}
        eta = found.predictor_means[0]
        law = likelihood.build(
            jnp.asarray(y[train]),
            {k[4:]: v for k, v in theta.items() if k[:4] == "lik."},
            data,
        )
        gradient, curvature = law.site_derivatives(eta)
        out = dict(
            case=case,
            spacing_km=spacing,
            corner_km=corner,
            shape=shape,
            mean_level=line[0],
            mean_slope=line[1],
            slope_field=SLOPE,
            train=train,
            y=y[train],
            place_km=place[train],
            theta_mode=np.asarray(found.theta_mode),
            **{k: v for k, v in theta.items()},
            latent_mean=np.asarray(found.latent_means[0]),
            latent_variance=np.asarray(found.latent_variances[0]),
            site_precision=-np.asarray(curvature),
            site_gradient=np.asarray(gradient),
            log_evidence=float(found.log_marginal_likelihood),
            seconds_search=searched,
            **{f"covariate_{k}": v[train] for k, v in covariates.items()},
        )
        if len(test):
            mean, variance = found.predict_moments(rows(test, line))
            out |= dict(
                test=test,
                test_mean=np.asarray(mean),
                test_variance=np.asarray(variance),
            )
        out["seconds"] = time.time() - began
        if (
            split == "all" and SLOPE
        ):  # the map, since its spread needs both fields at once
            grid = np.load(HERE / "data/us_grid.npz")
            east, north = np.meshgrid(grid["east_km"], grid["north_km"])
            land = grid["is_land"]
            at = np.column_stack([east[land], north[land]])
            mean, variance = found.predict_moments(
                design(at, grid["height_m"][land] / 1000, line)
            )
            out |= dict(map_mean=np.asarray(mean), map_variance=np.asarray(variance))
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **out)
        print(f"  {path.name}: {out['seconds']:.0f} s, {theta}", flush=True)
    with np.load(path) as stored:
        return {k: stored[k] for k in stored.files}


def score(fit, test):
    """The predicted value and the log density of each hidden reading."""
    nodes, w = np.polynomial.hermite_e.hermegauss(40)
    logw = np.log(w / w.sum())
    f = (
        fit["test_mean"][:, None]
        + np.sqrt(np.maximum(fit["test_variance"], 0))[:, None] * nodes
    )
    at = y[test][:, None]
    if KIND == "bernoulli":
        law, guess = dist.Bernoulli(logits=f), expit(f)
    elif KIND == "poisson":
        law, guess = dist.Poisson(jnp.exp(f)), np.exp(f)
    elif KIND == "negbin":
        law, guess = (
            dist.NegativeBinomial2(jnp.exp(f), float(fit["lik.size"])),
            np.exp(f),
        )
    elif KIND == "gev":
        from math import gamma

        s, xi = float(fit["lik.scale"]), float(fit["lik.shape"])
        inside = 1 + xi * (at - f) / s
        t = np.log(np.where(inside > 0, inside, 1.0))
        density = np.where(
            inside > 0, -np.log(s) - (1 + 1 / xi) * t - np.exp(-t / xi), -np.inf
        )
        return (f + s * (gamma(1 - xi) - 1) / xi) @ np.exp(logw), logsumexp(
            density + logw, axis=1
        )
    else:
        # Gaussian: exact, since quadrature misses noise much smaller than the spread of f
        mean, variance = (
            fit["test_mean"],
            fit["test_variance"] + 1 / float(fit["lik.prec"]),
        )
        return mean, -0.5 * (
            np.log(2 * np.pi * variance) + (y[test] - mean) ** 2 / variance
        )
    return np.asarray(guess) @ np.exp(logw), logsumexp(
        np.asarray(law.log_prob(at)) + logw, axis=1
    )


def nearby(train, test):
    """The average of the 12 nearest readings, by inverse square distance."""
    values, line = y[train], np.zeros(2)
    if "height" in covariates:  # after a line in height
        line = np.polyfit(covariates["height"][train], values, 1)
        values = values - np.polyval(line, covariates["height"][train])
    distance, order = cKDTree(place[train]).query(place[test], k=12)
    weight = 1 / np.maximum(distance, 1.0) ** 2
    back = (
        np.polyval(line, covariates["height"][test]) if "height" in covariates else 0.0
    )
    return back + (weight * values[order]).sum(1) / weight.sum(1)


def folds(name):
    rng = np.random.default_rng(0)
    if case.startswith("sst"):  # hidden where another pass of the satellite met cloud
        good = table["quality"].to_numpy() >= 4
        for k in range(5):
            clouded = table[f"clear_{k}"].to_numpy() == 0
            yield k, np.flatnonzero(~clouded), np.flatnonzero(clouded & good)
        return
    if case.startswith("faults"):  # the same good stations are hidden from every model
        fold, good = table["fold"].to_numpy(), table["failed"].to_numpy() == 0
        for k in range(5):
            yield k, np.flatnonzero(fold != k), np.flatnonzero((fold == k) & good)
        return
    if name == "random":
        fold = rng.permutation(len(y)) % 5
    else:
        square = np.unique(
            np.floor(place / side).astype(int), axis=0, return_inverse=True
        )[1].ravel()
        fold = (rng.permutation(square.max() + 1) % 5)[square]
    for k in range(5):
        yield k, np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def main():
    hidden = (
        ["blocks"]
        if case.startswith("sst")
        else ["random"]
        if case.startswith("faults")
        else ["blocks", "random"]
    )
    wanted = sys.argv[2:] or ["all", *hidden]
    print(
        f"{case}: {len(y)} readings, {np.prod(shape)} nodes {shape}, {spacing} km",
        flush=True,
    )
    if "all" in wanted:
        saved_fit("all", 0, np.arange(len(y)), np.array([], int))
    for name in [w for w in wanted if w != "all"]:
        parts, seconds = [], []
        for k, train, test in folds(name):
            fit = saved_fit(name, k, train, test)
            guess, density = score(fit, test)
            seconds.append(float(fit["seconds"]))
            parts.append(
                pd.DataFrame(
                    dict(
                        fold=k,
                        row=test,
                        east_km=place[test, 0],
                        north_km=place[test, 1],
                        observed=y[test],
                        gp=guess,
                        neighbours=nearby(train, test),
                        training_mean=y[train].mean(),
                        log_score=density,
                    )
                )
            )
        out = pd.concat(parts)
        out.to_csv(
            FITS / f"{case}.{name}.predictions.csv.gz", index=False, float_format="%.5g"
        )
        error = {
            c: np.sqrt(np.mean((out[c] - out["observed"]) ** 2))
            for c in ("gp", "neighbours", "training_mean")
        }
        won = sum(
            ((p["gp"] - p["observed"]) ** 2).mean()
            < ((p["neighbours"] - p["observed"]) ** 2).mean()
            for p in parts
        )
        print(
            f"{case} {name}: hidden {len(out)}, RMSE "
            + ", ".join(f"{k} {v:.3f}" for k, v in error.items())
            + f" | GP better in {won} of 5 | log score {out['log_score'].mean():.3f} | {np.mean(seconds):.0f} s a fit",
            flush=True,
        )


if __name__ == "__main__":
    main()
