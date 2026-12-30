"""The Student-t fits, by reweighted Gaussian solves.

    python fit_student.py faults        # broken thermometers, after fit_toys.py faults_gaussian
    python fit_student.py sst_all       # quality 2 and up, after fit_toys.py sst_all_gaussian
    python fit_student.py sst_cloudy    # quality 1 and up, after fit_toys.py sst_cloudy_gaussian

The search of pyrox-lgm did not converge with this likelihood: its curvature is negative at
an outlier, so a Newton step can leave the basin. The same mode is the fixed point of
Gaussian solves in which reading i has precision w_i / s², with

    w_i = (ν + 1) / (ν + r_i² / s²),   s² = mean(w_i r_i²),   ν = 4,

which is expectation-maximisation and always goes uphill. The precision Q + Aᵀ W A stays
sparse and positive definite. The kernel is the one the Gaussian fit found on the same
readings. Needs numpy, scipy and pandas only.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from saved_fits import load, posterior_precision, predict_latent, projector
from scipy.sparse.linalg import splu
from scipy.special import gammaln, logsumexp


HERE = Path(__file__).resolve().parent
FITS = HERE / "fits"
DF = 4.0
HOW = dict(
    permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0
)
WHICH = sys.argv[1]
if WHICH == "faults":
    SPLIT, column = "random", "high_c"
    table = pd.read_csv(HERE / "data/us_faults_20170115.csv")
else:
    SPLIT, column = "blocks", "sst_c"
    lowest = {"sst_all": 2, "sst_cloudy": 1}[WHICH]
    table = (
        pd.read_csv(HERE / "data/sst_doubtful_pass.csv.gz")
        .query("quality >= @lowest")
        .reset_index(drop=True)
    )
place, y = table[["east_km", "north_km"]].to_numpy(), table[column].to_numpy()
height = (
    table["height_m"].to_numpy() / 1000 if "height_m" in table else np.zeros(len(table))
)


def student(split, k):
    path = FITS / f"{WHICH}_student.{split}.{k}.npz"
    if not path.exists():
        began = time.time()
        fit = load(FITS / f"{WHICH}_gaussian.{split}.{k}.npz")
        up = height[fit["train"]]
        a, level = (
            projector(fit, fit["place_km"], up),
            fit["mean_level"] + fit["mean_slope"] * up,
        )
        s2, weight = 1 / float(fit["lik.prec"]), np.ones(len(fit["y"]))
        x = fit["latent_mean"]
        for step in range(200):
            fit["site_precision"] = weight / s2
            new = splu(posterior_precision(fit), **HOW).solve(
                a.T @ (fit["site_precision"] * (fit["y"] - level))
            )
            moved, x = np.abs(new - x).max(), new
            r2 = (fit["y"] - level - a @ x) ** 2
            weight = (DF + 1) / (DF + r2 / s2)
            s2 = np.mean(weight * r2)
            if moved < 1e-3:
                break
        for old in (
            "lik.prec",
            "theta_mode",
            "latent_variance",
            "log_evidence",
            "site_gradient",
            "seconds_search",
            "map_variance",
        ):
            fit.pop(old, None)
        fit |= {
            "case": f"{WHICH}_student",
            "latent_mean": x,
            "weight": weight,
            "lik.scale": np.sqrt(s2),
            "steps": step + 1,
        }
        if split != "all":
            mean, sd = predict_latent(fit, place[fit["test"]], height[fit["test"]])
            fit |= dict(test_mean=mean, test_variance=sd**2)
        elif (
            WHICH == "faults"
        ):  # the map of the mean, on the same 10 km grid as the Gaussian fit
            grid = np.load(HERE / "data/us_grid.npz")
            east, north = np.meshgrid(grid["east_km"], grid["north_km"])
            land = grid["is_land"]
            fit["map_mean"] = predict_latent(
                fit,
                np.column_stack([east[land], north[land]]),
                grid["height_m"][land] / 1000,
                sd=False,
            )[0]
        fit["seconds"] = time.time() - began
        np.savez_compressed(path, **fit)
        print(
            f"  {path.name}: {fit['seconds']:.0f} s, {step + 1} steps, scale {np.sqrt(s2):.3f}",
            flush=True,
        )
    return load(path)


def main():
    student("all", 0)
    # an even grid over f: over the sea its spread is up to 30 times the scale, and 40 Gauss-Hermite nodes miss the peak
    nodes = np.linspace(-8, 8, 2001)
    logw, parts = -0.5 * nodes**2 - logsumexp(-0.5 * nodes**2), []
    for k in range(5):
        fit = student(SPLIT, k)
        test, s = fit["test"], float(fit["lik.scale"])
        f = fit["test_mean"][:, None] + np.sqrt(fit["test_variance"])[:, None] * nodes
        law = (
            gammaln(2.5)
            - gammaln(2)
            - 0.5 * np.log(DF * np.pi * s**2)
            - 2.5 * np.log1p((y[test][:, None] - f) ** 2 / (DF * s**2))
        )
        parts.append(
            pd.DataFrame(
                dict(
                    fold=k,
                    row=test,
                    east_km=place[test, 0],
                    north_km=place[test, 1],
                    observed=y[test],
                    gp=fit["test_mean"],
                    log_score=logsumexp(law + logw, axis=1),
                )
            )
        )
    out = pd.concat(parts)
    out.to_csv(
        FITS / f"{WHICH}_student.{SPLIT}.predictions.csv.gz",
        index=False,
        float_format="%.5g",
    )
    print(
        "Student-t, hidden",
        len(out),
        "RMSE",
        np.sqrt(((out.gp - out.observed) ** 2).mean()).round(3),
        "by fold",
        [round(float(np.sqrt(((p.gp - p.observed) ** 2).mean())), 2) for p in parts],
        "log score",
        out.log_score.mean().round(3),
    )


if __name__ == "__main__":
    main()
