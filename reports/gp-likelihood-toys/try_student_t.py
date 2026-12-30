"""One faulty station: a Gaussian likelihood against a Student-t, on 2016-03-08.

    python try_student_t.py targets.csv

Needs pyrox-gp and pandas. The kernel is fixed (variance 46 °C², lengthscales 660 km and
1.56 km of height, taken from a Gaussian fit without the fault), so only the likelihood
and the way its sites are found change. Scores are on the good stations, in 10 folds. Every fit is saved in fits/ and is
never run again: delete its file to redo it.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyrox_gp as px
from numpyro import handlers

from saved_fits import load, predict_latent

jax.config.update("jax_enable_x64", True)

table = pd.read_csv(sys.argv[1])
y = table["one_day_high_c"].to_numpy(float)
bad = table["one_day_flag"].notna().to_numpy()  # the one station that failed a check
place = table[["east_km", "north_km"]].to_numpy()
height = table["height_m"].to_numpy()
slope, level = np.polyfit(height[~bad], y[~bad], 1)
near = (np.hypot(*(place - place[bad][0]).T) < 50) & ~bad
X = np.column_stack([place / 660, height / 1560])
folds = np.array_split(np.random.default_rng(0).permutation(np.flatnonzero(~bad)), 10)
print(
    f"faulty station reads {y[bad][0]} °C, the line in height says {level + slope * height[bad][0]:.1f} °C"
)

gauss, student = (
    px.GaussianLikelihood(noise_var=1.42),
    px.StudentTLikelihood(df=4.0, scale=1.0),
)
RUNS = {  # file name: label, likelihood, how the sites are found, leave the fault out?
    "clean_gaussian": ("Gaussian, fault left out", gauss, px.LaplaceInference(), True),
    "fault_gaussian": ("Gaussian, fault in", gauss, px.LaplaceInference(), False),
    "fault_student_ep": (
        "Student-t, EP, fault in",
        student,
        px.ExpectationPropagation(max_iter=300),
        False,
    ),
    "fault_student_pl": (
        "Student-t, posterior linearisation",
        student,
        px.PosteriorLinearization(max_iter=300),
        False,
    ),
    "fault_student_laplace": (
        "Student-t, damped Laplace",
        student,
        px.LaplaceInference(damping=0.5, max_iter=300),
        False,
    ),
}
FITS = Path(sys.argv[1]).resolve().parent / "fits"
FITS.mkdir(exist_ok=True)


def saved_fit(name, split, train):
    """One fit, read from its file, or run and written there."""
    path = FITS / f"{name}.{split}.npz"
    if not path.exists():
        _, likelihood, strategy, _ = RUNS[name]
        prior = px.GPPrior(
            px.Matern(pyrox_name="k", nu=2.5, init_variance=46.0),
            jnp.asarray(X[train]),
            mean_fn=lambda Z: level + slope * 1560 * Z[:, 2],
            jitter=1e-5,
        )
        with handlers.seed(rng_seed=0):
            post = prior.condition_nongauss(
                likelihood, jnp.asarray(y[train]), strategy=strategy
            )
        np.savez(
            path,
            likelihood=name,
            target="one_day_high_c",
            stations=table["station"].to_numpy(str)[train],
            y=y[train],
            inputs=np.column_stack([place / 100, height / 1000])[train],
            variance=46.0,
            lengthscales=np.array([6.6, 6.6, 1.56]),
            mean_level=level,
            mean_slope=slope * 1000,
            jitter=1e-5,
            site_precision=np.asarray(post.site_nat2),
            weights=np.asarray(post.site_posterior.weights),
            latent_mean=np.asarray(post.q_mean),
            latent_variance=np.asarray(post.q_var),
            log_evidence=float(post.log_marginal_approx),
            converged=bool(post.converged),
        )
    return load(path)


for name, (label, _, _, drop) in RUNS.items():
    keep = lambda rows: rows[~bad[rows]] if drop else rows
    saved_fit(name, "all.0", keep(np.arange(len(y))))
    error, converged = np.zeros(len(y)), 0
    for part, test in enumerate(folds):
        fitted = saved_fit(
            name, f"random.{part}", keep(np.setdiff1d(np.arange(len(y)), test))
        )
        mean, _ = predict_latent(
            fitted, np.column_stack([place / 100, height / 1000])[test]
        )
        error[test] = mean - y[test]
        converged += bool(fitted["converged"])
    rmse = [np.sqrt(np.mean(error[k] ** 2)) for k in (~bad, near)]
    print(
        f"{label:36s} RMSE {rmse[0]:.2f} °C, within 50 km of the fault {rmse[1]:.2f} °C "
        f"({near.sum()} stations), converged {converged}/10",
        flush=True,
    )
