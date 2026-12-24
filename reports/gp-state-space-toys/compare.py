"""The scores of the report beyond the typical error, from the saved predictions alone.

python compare.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import genextreme, norm, poisson

from saved_fits import load

HERE = Path(__file__).resolve().parent
FITS = HERE / "fits"


def held(case, split):
    path = FITS / f"{case}.{split}.predictions.csv"
    return pd.read_csv(path) if path.exists() else None


print("Gaussian cases: share of hidden readings inside the 90 % band, and median width")
for case, split in [
    ("transport", "blocks1"),
    ("transport", "blocks10"),
    ("transport", "blocks30"),
    ("co2", "future"),
    ("hottest_gaussian", "random"),
]:
    if (h := held(case, split)) is None:
        continue
    scale = {
        k: float(load(FITS / f"{case}.{split}.{k}.npz")["scale"])
        for k in h.fold.unique()
    }
    sd = np.sqrt(h.latent_sd**2 + h.fold.map(scale) ** 2)
    print(
        f"  {case} {split}: {np.mean(abs(h.observed - h.gp) < norm.ppf(0.95) * sd):.3f}, {2 * norm.ppf(0.95) * sd.median():.2f}"
    )

print("Bernoulli: log score of the chance of rain")
for split in ("blocks1", "blocks10"):
    if (h := held("wet_day", split)) is None:
        continue
    for c in ("gp", "month", "neighbour_days"):
        p = h[c].clip(1e-3, 1 - 1e-3)
        print(
            f"  {split} {c}: Brier {np.mean((p - h.observed) ** 2):.4f}, log score {np.mean(np.log(np.where(h.observed == 1, p, 1 - p))):.4f}"
        )

print("Counts: log score of a Poisson about each rival's mean")
for case, split in [
    ("hot_days", "random"),
    ("hot_days", "decades"),
    ("hot_days", "future"),
    ("heavy_rain", "random"),
    ("heavy_rain", "decades"),
]:
    if (h := held(case, split)) is None:
        continue
    out = {
        c: poisson.logpmf(h.observed, h[c].clip(0.05)).mean()
        for c in ("visible_mean", "near_years", "month")
        if c in h
    }
    print(
        f"  {case} {split}: gp {h.log_score.mean():.2f} "
        + " ".join(f"{c} {v:.2f}" for c, v in out.items())
    )

print(
    "Yearly maxima: log score of one GEV fitted to all, or to the ten nearest, visible years"
)
series = pd.read_csv(HERE / "series" / "hottest.csv").dropna()


def gev_fit(y):
    def loss(p):
        with np.errstate(all="ignore"):
            value = -genextreme.logpdf(y, -p[2], loc=p[0], scale=np.exp(p[1])).sum()
        return value if np.isfinite(value) else 1e6

    p = minimize(
        loss,
        [y.mean() - 0.5, np.log(y.std()), -0.2],
        method="Nelder-Mead",
        options={"maxiter": 2000},
    ).x
    return p[0], np.exp(p[1]), p[2]


for split in ("random", "decades", "future"):
    if (h := held("hottest", split)) is None or (
        g := held("hottest_gaussian", split)
    ) is None:
        continue
    flat = []
    for _, part in h.groupby("fold"):
        visible = series[~series.t.isin(part.date)].y.to_numpy()
        m, s, xi = gev_fit(visible)
        flat.append(genextreme.logpdf(part.observed, -xi, loc=m, scale=s))
    flat = np.concatenate(flat)
    print(
        f"  {split}: GEV on a moving curve {h.log_score.mean():.2f}, Gaussian on a moving curve {g.log_score.mean():.2f}, "
        f"one fixed GEV {flat.mean():.2f} ({np.isinf(flat).sum()} impossible) | GEV RMSE {np.sqrt(np.mean((h.gp - h.observed) ** 2)):.2f} Gaussian RMSE {np.sqrt(np.mean((g.gp - g.observed) ** 2)):.2f}"
    )

print(
    "Wrong dates: the curve in January to June 2016, against the curve with those days removed"
)
gap = pd.read_csv(HERE / "series" / "station_gap.csv")
half = gap.date.between("2016-01-01", "2016-06-30").to_numpy()
near = gap.date.between("2015-12-01", "2016-07-31").to_numpy() & ~half
usual = (
    gap[gap.date.str[5:7].astype(int).le(6) & ~half]
    .y.agg(["mean", "std"])
    .round(2)
    .tolist()
)
print("  usual gap in January to June of the other years (mean, spread):", usual)
clean = load(FITS / "gap_clean.all.0.npz")
for case in (
    "gap_clean",
    "gap_gaussian",
    "gap_gaussian_fixed",
    "gap_student_ep",
    "gap_student_pl",
    "gap_student_laplace",
):
    if not (FITS / f"{case}.all.0.npz").exists():
        continue
    f = load(FITS / f"{case}.all.0.npz")
    away = f["latent_mean"] - clean["latent_mean"]
    print(
        f"  {case}: typical {np.sqrt(np.mean(away[half] ** 2)):.2f}, worst {np.abs(away[half]).max():.2f}, month either side {np.sqrt(np.mean(away[near] ** 2)):.2f}, "
        f"scale {float(f['scale']):.2f}, converged {bool(f['converged'])}, passes {int(f['passes'])}, evidence {float(f['log_evidence']):.1f}"
    )
