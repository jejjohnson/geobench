"""Check that each target suits its likelihood: a GP against simple rivals, held out.

    python try_likelihoods.py targets.csv <case>      # a key of CASES

Every fit is saved in fits/<case>.<split>.<fold>.npz as soon as it is done, and a saved
fit is never run again: delete its file to redo it. `saved_fits.py` predicts from the
files with numpy alone. The split "all" is one fit to every station, for the maps.

Needs pyrox-gp, pyrox-xtreme (for gev) and pandas. Laplace sites, a Matérn-5/2 kernel on
position and height, a mean that is a line in height, and the best single kernel (MAP).
This is a check on the data. It is not the fully Bayesian treatment of the page.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
import pyrox_gp as px
from numpyro import handlers
from scipy.optimize import minimize
from scipy.special import logsumexp

from saved_fits import load, predict_latent

jax.config.update("jax_enable_x64", True)


def gev(f, th, _):
    from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV

    return GEV(loc=f, scale=th["scale"], shape=th["shape"])


# column, distribution of y given f; the extra settings are (scale, shape)
CASES = {
    "gaussian": ("mean_high_c", lambda f, th, _: dist.Normal(f, th["scale"])),
    "bernoulli": ("wet_day", lambda f, th, _: dist.Bernoulli(logits=f)),
    "poisson": ("hot_days", lambda f, th, _: dist.Poisson(jnp.exp(f))),
    "negbin": (
        "hot_days",
        lambda f, th, _: dist.NegativeBinomial2(jnp.exp(f), th["scale"]),
    ),
    "heavy_poisson": ("heavy_rain_days", lambda f, th, _: dist.Poisson(jnp.exp(f))),
    "heavy_negbin": (
        "heavy_rain_days",
        lambda f, th, _: dist.NegativeBinomial2(jnp.exp(f), th["scale"]),
    ),
    "gev": ("hottest_c", gev),
    "gumbel": ("hottest_c", lambda f, th, _: dist.Gumbel(f, th["scale"])),
    "max_gaussian": ("hottest_c", lambda f, th, _: dist.Normal(f, th["scale"])),
}
table, case = pd.read_csv(sys.argv[1]), sys.argv[2]
FITS = Path(sys.argv[1]).resolve().parent / "fits"
column, make_dist = CASES[case]
table = table[table[column].notna()].reset_index(drop=True)
y = table[column].to_numpy(float)
place = table[["east_km", "north_km"]].to_numpy()
height = table["height_m"].to_numpy() / 1000.0
X = np.column_stack([place / 100.0, height])  # 100 km, 100 km, km
COUNT, LABEL = column in ("hot_days", "heavy_rain_days"), column == "wet_day"
centre = {True: 0.0, False: y.mean()}[LABEL] if not COUNT else np.log(y.mean())
spread = 1.0 if COUNT or LABEL else y.std()

# p = log variance, log ℓ_xy, log ℓ_height, log scale, shape (squashed), mean, slope
START = np.array([np.log(spread**2), 1.0, 0.0, 0.0, 0.0, centre, 0.0])
WIDTH = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0 * spread, 3.0 * spread])


def settings(p):
    return {
        "scale": jnp.exp(p[3]),
        "shape": -0.2 + 0.3 * jnp.tanh(p[4]),
    }  # in (-0.5, 0.1)


def fit(p, X, y):
    stretch = jnp.exp(jnp.array([p[1], p[1], p[2]]))
    prior = px.GPPrior(
        px.Matern(pyrox_name="k", nu=2.5),
        X / stretch,
        mean_fn=lambda Z: p[5] + p[6] * Z[:, 2] * stretch[2],
        jitter=1e-5,
    )
    likelihood = px.DistLikelihood(make_dist, theta=settings(p))
    values = {"k.variance": jnp.exp(p[0]), "k.lengthscale": 1.0}
    with handlers.seed(rng_seed=0), handlers.substitute(data=values):
        post = prior.condition_nongauss(
            likelihood, y, strategy=px.LaplaceInference(max_iter=100)
        )
    return post, stretch, values


@jax.jit
@jax.value_and_grad
def loss(p, X, y):
    return -fit(p, X, y)[0].log_marginal_approx + 0.5 * jnp.sum(
        ((p - START) / WIDTH) ** 2
    )


def search(train):
    """The best settings for these stations, and the posterior under them."""

    def objective(p):
        # a step can try settings under which some value is impossible, or a solve fails
        try:
            value, slope = (
                np.asarray(a, float) for a in loss(jnp.asarray(p), X[train], y[train])
            )
        except Exception:
            return 1e6, np.zeros_like(p)
        good = np.isfinite(value) and np.isfinite(slope).all()
        return (value, slope) if good else (1e6, np.zeros_like(p))

    # A bounded tail can make a start impossible for some stations, which leaves the
    # search stuck there, so the GEV starts from a wide law as well and keeps the best.
    starts = (
        [START, START + np.array([0, 0, 0, 0.7, 0.4, 0, 0])]
        if case == "gev"
        else [START]
    )
    options = {"maxiter": 80}
    runs = [
        minimize(objective, s, jac=True, method="L-BFGS-B", options=options)
        for s in starts
    ]
    found = min(runs, key=lambda run: run.fun)
    if found.fun >= 1e6:
        raise RuntimeError(f"{case}: every start was impossible for these stations")
    post, stretch, _ = fit(
        jnp.asarray(found.x), jnp.asarray(X[train]), jnp.asarray(y[train])
    )
    return found.x, float(found.fun), post, stretch


def saved_fit(split, fold, train):
    """The fit for one fold: read from its file, or run and written there."""
    path = FITS / f"{case}.{split}.{fold}.npz"
    if not path.exists():
        began = time.time()
        p, loss_reached, post, stretch = search(train)
        s = settings(p)
        path.parent.mkdir(exist_ok=True)
        np.savez(
            path,
            likelihood=case,
            target=column,
            stations=table["station"].to_numpy(str)[train],
            y=y[train],
            inputs=X[train],  # east and north in 100 km, height in km
            search_vector=p,
            variance=np.exp(p[0]),
            lengthscales=np.asarray(stretch),
            scale=float(s["scale"]),
            shape=float(s["shape"]),
            mean_level=p[5],
            mean_slope=p[6],
            jitter=1e-5,
            site_precision=np.asarray(post.site_nat2),
            weights=np.asarray(post.site_posterior.weights),
            latent_mean=np.asarray(post.q_mean),
            latent_variance=np.asarray(post.q_var),
            log_evidence=float(post.log_marginal_approx),
            loss=loss_reached,
            converged=bool(post.converged),
            seconds=time.time() - began,
        )
    return load(path)


def predict(split, fold, train, test):
    saved = saved_fit(split, fold, train)
    p, s = saved["search_vector"], settings(saved["search_vector"])
    mean, variance = predict_latent(saved, X[test])
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    f = mean[:, None] + np.sqrt(variance)[:, None] * nodes
    law = make_dist(jnp.asarray(f), s, None)
    log_weights = np.log(weights / weights.sum())
    score = logsumexp(np.asarray(law.log_prob(y[test][:, None])) + log_weights, axis=1)
    if case in (
        "gaussian",
        "max_gaussian",
    ):  # exact: quadrature misses noise much smaller than the spread of f
        spread = variance + float(s["scale"]) ** 2
        score = -0.5 * (np.log(2 * np.pi * spread) + (y[test] - mean) ** 2 / spread)
    # the median of f, through the link
    guess = 1 / (1 + np.exp(-f)) @ np.exp(log_weights) if LABEL else mean
    guess = np.exp(guess) if COUNT else guess
    if case == "gumbel":
        guess = guess + 0.5772 * float(s["scale"])
    if case == "gev":
        guess = np.asarray(make_dist(mean, s, None).mean)
    return guess, score, bool(saved["converged"]), p


def nearby(train, test):  # inverse-distance weights of the 12 nearest stations
    values = y[train]
    line = np.zeros(2)
    if not (COUNT or LABEL):  # temperatures: after a line in height
        line = np.polyfit(height[train], values, 1)
        values = values - np.polyval(line, height[train])
    distance = np.hypot(*(place[test][:, None] - place[train][None]).transpose(2, 0, 1))
    order = np.argsort(distance, axis=1)[:, :12]
    weight = 1 / np.maximum(np.take_along_axis(distance, order, 1), 1.0) ** 2
    return np.polyval(line, height[test]) + (weight * values[order]).sum(
        1
    ) / weight.sum(1)


def main():
    rng = np.random.default_rng(0)
    corners = np.floor(place / 200.0).astype(int)
    square = np.unique(corners, axis=0, return_inverse=True)[1].ravel()
    wanted = sys.argv[3:]  # "all", "random" or "squares", to run one split alone
    if not wanted or "all" in wanted:
        saved_fit("all", 0, np.arange(len(y)))
    splits = {
        "random stations": rng.permutation(len(y)) % 5,
        "200 km squares": (rng.permutation(square.max() + 1) % 5)[square],
    }
    began = time.time()
    for name, fold in splits.items():
        if wanted and not any(word in name for word in wanted):
            continue
        guess, score, rival, base = (np.zeros(len(y)) for _ in range(4))
        converged, found = [], []
        for part in range(5):
            train, test = np.flatnonzero(fold != part), np.flatnonzero(fold == part)
            if name == "random stations":  # equal sizes, so that jax compiles once
                train = train[: len(y) - -(-len(y) // 5)]
            guess[test], score[test], ok, p = predict(
                name.split()[0 if "random" in name else -1], part, train, test
            )
            rival[test], base[test] = nearby(train, test), y[train].mean()
            converged.append(ok), found.append(p)
        pd.DataFrame(
            {
                "station": table["station"],
                "fold": fold,
                "observed": y,
                "gp": guess,
                "neighbours": rival,
                "training_mean": base,
                "log_score": score,
            }
        ).to_csv(
            FITS
            / f"{case}.{name.split()[0 if 'random' in name else -1]}.predictions.csv",
            index=False,
        )
        error = [np.sqrt(np.mean((g - y) ** 2)) for g in (guess, rival, base)]
        p = np.median(found, axis=0)
        print(
            f"{case:12s} n={len(y)} {name:15s} RMSE gp {error[0]:.3f} nearby {error[1]:.3f} "
            f"mean {error[2]:.3f} | log score {score.mean():.3f} | converged {sum(converged)}/5 "
            f"| sd {np.exp(p[0] / 2):.2f} l_xy {100 * np.exp(p[1]):.0f} km l_h {np.exp(p[2]):.2f} km "
            f"scale {np.exp(p[3]):.2f} shape {float(settings(p)['shape']):.2f} | {time.time() - began:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
