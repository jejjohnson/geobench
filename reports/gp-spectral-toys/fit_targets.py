"""Fit the spectral GP to each target, held out, against simple rivals.

    python fit_targets.py <case> [split ...]     # a key of CASES; splits: all, random, blocks

f = Φ_θ w with w ~ N(0, I): sines on a box from kernellib, a Matérn-5/2 kernel with one
length east and one north, and a constant. Gaussian cases use the exact evidence; the others
Laplace on the weights. The kernel is the best single one (MAP), so this checks the data and is
not the fully Bayesian treatment of the page.

Every fit is saved in fits/<case>.<split>.<fold>.npz as soon as it is done, and a saved fit
is never run again: delete its file to redo it. `saved_fits.py` predicts from the files with
numpy alone. The split "all" is one fit to every row, for the maps.
"""

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pandas as pd
from jax.scipy.special import gammaln
from jax.scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from saved_fits import load

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
FITS = HERE / "fits"


# log p(y | f): `scale` and `shape` are the extra settings, `a` the sea area of a cell
def gaussian(y, f, s, a):
    return (
        -0.5 * ((y - f) / s["scale"]) ** 2
        - jnp.log(s["scale"])
        - 0.5 * jnp.log(2 * jnp.pi)
    )


def student(y, f, s, a):
    nu, z = s["shape"], (y - f) / s["scale"]
    front = (
        gammaln((nu + 1) / 2)
        - gammaln(nu / 2)
        - 0.5 * jnp.log(nu * jnp.pi)
        - jnp.log(s["scale"])
    )
    return front - (nu + 1) / 2 * jnp.log1p(z**2 / nu)


def bernoulli(y, f, s, a):
    return y * f - jnp.logaddexp(0.0, f)


def poisson(y, f, s, a):
    return y * (f + jnp.log(a)) - a * jnp.exp(f) - gammaln(y + 1)


def negbin(y, f, s, a):
    k, m = s["scale"], a * jnp.exp(f)
    return (
        gammaln(y + k)
        - gammaln(k)
        - gammaln(y + 1)
        + k * jnp.log(k / (k + m))
        + y * jnp.log(m / (k + m))
    )


def gev(y, f, s, a):
    xi, t = s["shape"], 1 + s["shape"] * (y - f) / s["scale"]
    log_t = jnp.log(jnp.where(t > 0, t, 1.0))
    value = -jnp.log(s["scale"]) - (1 + 1 / xi) * log_t - jnp.exp(-log_t / xi)
    return jnp.where(t > 0, value, -jnp.inf)


def gumbel(y, f, s, a):
    z = (y - f) / s["scale"]
    return -jnp.log(s["scale"]) - z - jnp.exp(-z)


# file, column, likelihood, sines east and north, half-widths of the box (1000 km), first lengths
TRACKS = ("tracks.csv", (36, 22), (10.2, 3.2), (1.0, 0.3))
STORMS = ("storms.csv", (24, 16), (5.6, 2.8), (1.0, 0.5))
SEA = ("hottest_sea.csv", (16, 12), (2.0, 1.4), (0.8, 0.5))
CASES = {
    "sla_gaussian": (*TRACKS, "sla_cm", gaussian),
    "sla_ten_days": (
        *TRACKS,
        "sla_cm",
        gaussian,
    ),  # the poor choice: one cycle, too rough
    "raw_gaussian": (*TRACKS, "raw_cm", gaussian),
    "raw_student": (*TRACKS, "raw_cm", student),
    "rain_bernoulli": (*TRACKS, "rain", bernoulli),
    "births_poisson": (*STORMS, "births", poisson),
    "births_negbin": (*STORMS, "births", negbin),
    "hottest_gev": (*SEA, "hottest_c", gev),
    "hottest_gumbel": (*SEA, "hottest_c", gumbel),
    "hottest_gaussian": (*SEA, "hottest_c", gaussian),
}
case = sys.argv[1]
name, sizes, half_widths, first_lengths, column, log_lik = CASES[case]
if (
    "--sizes" in sys.argv
):  # another number of sines: python fit_targets.py sla_gaussian --sizes 32 14
    at = sys.argv.index("--sizes")
    sizes, sys.argv = (
        (int(sys.argv[at + 1]), int(sys.argv[at + 2])),
        sys.argv[:at] + sys.argv[at + 3 :],
    )
    FITS = HERE / "fits_by_size" / f"{sizes[0]}x{sizes[1]}"
table = pd.read_csv(HERE / name)
if case == "sla_ten_days":
    table = table[table["cycle"] == 270]
table = table[table[column].notna()].reset_index(drop=True)
X, y = table[["x_1000km", "y_1000km"]].to_numpy(), table[column].to_numpy(float)
area = table["sea_area"].to_numpy() if "sea_area" in table else np.ones(len(y))
YEARS = np.unique(table["year"]) if "year" in table else np.array([])
GAUSS, COUNT, LABEL = log_lik is gaussian, column == "births", column == "rain"
robust_sd = 1.4826 * np.median(np.abs(y - np.median(y)))
SPREAD = 1.0 if COUNT or LABEL else robust_sd
CENTRE = {True: np.log(max(y.mean(), 1e-9) / (1 - y.mean() * LABEL) / area.mean())}.get(
    COUNT or LABEL, np.median(y)
)
# search vector: log variance, log ℓ east, log ℓ north, log scale, shape before squashing
START = np.array(
    [
        2 * np.log(SPREAD),
        *np.log(first_lengths),
        np.log(SPREAD / 2),
        0.7 * (log_lik is gev),
    ]
)
CONSTANT_SD, YEAR_SD = 3.0 * SPREAD, SPREAD


def settings(p):
    if log_lik is gev:
        return {
            "scale": jnp.exp(p[3]),
            "shape": -0.25 + 0.24 * jnp.tanh(p[4]),
        }  # in (-0.49, -0.01)
    return {
        "scale": jnp.exp(p[3]),
        "shape": 1.0 + jnp.exp(p[4] + 1.0),
    }  # degrees of freedom


BOX = kl.LaplaceEigenfunctionFeatures(sizes, L=half_widths)
UNIT = BOX.fit(
    kl.Matern(variance=1.0, lengthscale=jnp.ones(2), nu=2.5), jnp.zeros((1, 2))
)


def bare_basis(X, year):
    """The columns without the kernel: they are computed once and never change with θ."""
    ones = np.ones((len(X), 1))
    years = (
        (year[:, None] == YEARS[None]).astype(float)
        if len(YEARS)
        else np.zeros((len(X), 0))
    )
    root = np.sqrt(np.asarray(kl_density(jnp.zeros(3))))
    return np.hstack([np.asarray(UNIT(jnp.asarray(X))) / root, ones, years])


def kl_density(p):
    """S_θ at the sines' frequencies, read off kernellib's own features."""
    kernel = kl.Matern(variance=jnp.exp(p[0]), lengthscale=jnp.exp(p[1:3]), nu=2.5)
    from kernellib._spectral._laplace import _density

    return _density(kernel, UNIT.frequencies)


def root_s(p):
    return jnp.concatenate(
        [jnp.sqrt(kl_density(p)), jnp.array([CONSTANT_SD] + [YEAR_SD] * len(YEARS))]
    )


def log_prior(p):
    return -0.5 * jnp.sum((p - START) ** 2)


# ── Gaussian: after one pass over the data, the evidence costs M³ whatever N is ──
@jax.jit
@jax.value_and_grad
def gaussian_loss(p, BtB, Bty, yty, n):
    r, s2 = root_s(p), jnp.exp(2 * p[3])
    H = jnp.eye(len(r)) + r[:, None] * BtB * r / s2
    L = jnp.linalg.cholesky(H)
    b = r * Bty / s2
    half = jax.scipy.linalg.solve_triangular(L, b, lower=True)
    evidence = (
        -0.5 * (yty / s2 - half @ half)
        - jnp.log(jnp.diag(L)).sum()
        - 0.5 * n * jnp.log(2 * jnp.pi * s2)
    )
    return -evidence - log_prior(p)


# ── the others: Laplace on the weights ──
def slopes(f, y, s, a):
    lik = lambda f: log_lik(y, f, s, a).sum()
    first, second = jax.jvp(jax.grad(lik), (f,), (jnp.ones_like(f),))
    return first, second


def curvature(f, y, s, a):
    """A positive curvature to step with. The Student-t's own can be negative."""
    if log_lik is student:
        return (s["shape"] + 1) / (s["shape"] * s["scale"] ** 2 + (y - f) ** 2)
    return jnp.maximum(-slopes(f, y, s, a)[1], 1e-8)


def fisher_or_curvature(f, y, s, a):
    if log_lik is student:  # Gauss–Newton: the expected curvature
        return jnp.full_like(f, (s["shape"] + 1) / (s["shape"] + 3) / s["scale"] ** 2)
    return -slopes(f, y, s, a)[1]


def precision(B, r, W):
    return jnp.eye(len(r)) + r[:, None] * (B.T @ (W[:, None] * B)) * r


@jax.jit
def newton(p, w, B, y, m, a):
    r, s = root_s(p), settings(p)
    goal = lambda w: log_lik(y, m + B @ (r * w), s, a).sum() - 0.5 * w @ w

    def step(state):
        w, value, _, count = state
        f = m + B @ (r * w)
        slope = r * (B.T @ slopes(f, y, s, a)[0]) - w
        move = cho_solve(
            (jnp.linalg.cholesky(precision(B, r, curvature(f, y, s, a))), True), slope
        )
        sizes = 0.5 ** jnp.arange(8.0)
        values = jnp.nan_to_num(
            jax.lax.map(lambda t: goal(w + t * move), sizes), nan=-jnp.inf
        )
        best = jnp.argmax(values)
        better = values[best] > value
        return (
            jnp.where(better, w + sizes[best] * move, w),
            jnp.maximum(values[best], value),
            values[best] - value,
            count + 1,
        )

    start = (w, goal(w), jnp.inf, 0)
    return jax.lax.while_loop(
        lambda s: (s[2] > 1e-7 * (1 + jnp.abs(s[1]))) & (s[3] < 60), step, start
    )


@jax.jit
@jax.value_and_grad
def laplace_loss(p, w, B, y, m, a):
    """w is the mode. One exact Newton step from it carries dŵ/dθ into the gradient."""
    r, s = root_s(p), settings(p)
    f = m + B @ (r * w)
    slope = r * (B.T @ slopes(f, y, s, a)[0]) - w
    H = jax.lax.stop_gradient(precision(B, r, -slopes(f, y, s, a)[1]))
    w = w + jnp.linalg.solve(H, slope)
    f = m + B @ (r * w)
    L = jnp.linalg.cholesky(precision(B, r, fisher_or_curvature(f, y, s, a)))
    return -(
        log_lik(y, f, s, a).sum() - 0.5 * w @ w - jnp.log(jnp.diag(L)).sum()
    ) - log_prior(p)


def fit(B, y, a, start):
    """The best settings, the weights and the Cholesky factor of their precision."""
    B, y, a = jnp.asarray(B), jnp.asarray(y), jnp.asarray(a)
    M, calls = B.shape[1], [0]
    if GAUSS:
        z = y - CENTRE
        moments = (B.T @ B, B.T @ z, z @ z, float(len(y)))

    def first_weights(p):
        """Zero, or for a law with a limit the least-squares fit, which starts f near the readings."""
        if log_lik not in (gev, gumbel, student):
            return jnp.zeros(M)
        r = root_s(p)
        return jnp.linalg.solve(
            precision(B, r, jnp.full(len(y), jnp.exp(-2 * p[3]))),
            r * (B.T @ (y - CENTRE)) * jnp.exp(-2 * p[3]),
        )

    state = {"w": first_weights(jnp.asarray(start))}

    def objective(p):
        calls[0] += 1
        p = jnp.asarray(p)
        if GAUSS:
            value, slope = gaussian_loss(p, *moments)
        else:
            for w in (
                state["w"],
                first_weights(p),
            ):  # the last mode may be impossible under new settings
                w, value, _, _ = newton(p, w, B, y, CENTRE, a)
                if np.isfinite(value):
                    break
            else:
                return 1e8, np.zeros(5)
            state["w"] = w
            value, slope = laplace_loss(p, w, B, y, CENTRE, a)
        if not (np.isfinite(value) and np.isfinite(slope).all()):
            return 1e8, np.zeros(5)
        return float(value), np.asarray(slope)

    found = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 60, "ftol": 1e-7},
    )
    p = jnp.asarray(found.x)
    r, s = root_s(p), settings(p)
    if GAUSS:
        L = jnp.linalg.cholesky(
            jnp.eye(M) + r[:, None] * moments[0] * r / s["scale"] ** 2
        )
        w = cho_solve((L, True), r * moments[1] / s["scale"] ** 2)
    else:
        w, _, _, _ = newton(p, state["w"], B, y, CENTRE, a)
        L = jnp.linalg.cholesky(
            precision(B, r, fisher_or_curvature(CENTRE + B @ (r * w), y, s, a))
        )
    evidence = -(found.fun + float(log_prior(p)))
    return found, np.asarray(w), np.asarray(L), evidence, calls[0]


def saved_fit(split, fold, train, start):
    path = FITS / f"{case}.{split}.{fold}.npz"
    if (
        path.exists() and split == "all"
    ):  # a fold is asked for only when its predictions are missing
        return load(path)
    began = time.time()
    year = table["year"].to_numpy()[train] if len(YEARS) else None
    B = bare_basis(X[train], year)
    found, w, L, evidence, calls = fit(B, y[train], area[train], start)
    s = settings(found.x)
    w = w.copy()
    saved = dict(
        likelihood=log_lik.__name__, target=column, n_train=len(train), sizes=np.array(sizes),
        half_widths=np.array(half_widths), search_vector=found.x, variance=np.exp(found.x[0]),
        lengthscales=np.exp(found.x[1:3]), scale=float(s["scale"]), shape=float(s["shape"]),
        centre=CENTRE, constant_prior_sd=CONSTANT_SD, year_prior_sd=YEAR_SD,
        first_year=YEARS[0] if len(YEARS) else 0, weights=w, log_evidence=evidence,
        converged=bool(found.success), evaluations=calls, seconds=time.time() - began,
    )  # fmt: skip
    path.parent.mkdir(exist_ok=True, parents=True)
    full = dict(saved, precision_cholesky=L.astype(np.float32))
    np.savez_compressed(path, **(full if split == "all" else saved))
    return full


def predict(saved, rows):
    """Mean and variance of f at these rows of the table."""
    B = bare_basis(X[rows], table["year"].to_numpy()[rows] if len(YEARS) else None)
    phi = B * np.asarray(root_s(jnp.asarray(saved["search_vector"])))
    mean = float(saved["centre"]) + phi @ saved["weights"]
    half = jax.scipy.linalg.solve_triangular(
        jnp.asarray(saved["precision_cholesky"], float), phi.T, lower=True
    )
    return mean, np.asarray((half**2).sum(0))


NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())


def judge(saved, rows):
    """The predicted value, and the log score of what was observed."""
    mean, variance = predict(saved, rows)
    s = {k: float(saved[k]) for k in ("scale", "shape")}
    f = mean[:, None] + np.sqrt(variance)[:, None] * NODES
    score = logsumexp(
        np.asarray(log_lik(y[rows][:, None], f, s, area[rows][:, None])) + LOG_WEIGHTS,
        axis=1,
    )
    if GAUSS:  # exact: quadrature misses noise much smaller than the spread of f
        spread = variance + s["scale"] ** 2
        return (
            mean,
            -0.5 * (np.log(2 * np.pi * spread) + (y[rows] - mean) ** 2 / spread),
            variance,
        )
    if LABEL:
        return 1 / (1 + np.exp(-f)) @ np.exp(LOG_WEIGHTS), score, variance
    if COUNT:
        return area[rows] * np.exp(mean + variance / 2), score, variance
    if log_lik is gev:
        from scipy.special import gamma

        return (
            mean + s["scale"] * (gamma(1 - s["shape"]) - 1) / s["shape"],
            score,
            variance,
        )
    return mean + 0.5772 * s["scale"] * (log_lik is gumbel), score, variance


def nearest(train, test, k):
    """The average of the k nearest rows, nearer ones counting more.

    For the hottest sea both sides answer the same question, the law of the yearly maximum at
    a place: the neighbours give their mean over the years, plus what each year added everywhere.
    """
    values, places, now = y[train] / area[train], X[train], np.zeros(len(test))
    if len(YEARS):
        t = table.iloc[train]
        by_year = t.groupby("year")[column].mean()
        means = t.groupby(["x_1000km", "y_1000km"])[column].mean()
        places, values = np.array(means.index.tolist()), means.to_numpy()
        now = (by_year - by_year.mean()).loc[table["year"].to_numpy()[test]].to_numpy()
    far, near = cKDTree(places).query(X[test], k=k)
    weight = (np.ones(len(places)) if len(YEARS) else area[train])[near] / np.maximum(
        far, 0.01
    ) ** 2
    return ((weight * values[near]).sum(1) / weight.sum(1) + now) * area[test]


def folds():
    """Two ways to hide a fifth: at random, and in whole pieces."""
    rng = np.random.default_rng(0)
    if "satellite_pass" in table:  # a whole pass of the satellite
        piece = table["satellite_pass"].to_numpy()
    else:  # squares of 10 degrees for the storms, 5 degrees for the sea in every year
        side = 10.0 if COUNT else 5.0
        cells = np.floor(table[["longitude", "latitude"]].to_numpy() / side).astype(int)
        piece = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    ids = np.unique(piece, return_inverse=True)[1].ravel()
    if len(
        YEARS
    ):  # a cell is hidden in all of its years, or its other years give it away
        cell = np.unique(X, axis=0, return_inverse=True)[1].ravel()
        random = (rng.permutation(cell.max() + 1) % 5)[cell]
    else:
        random = rng.permutation(len(y)) % 5
    return {"random": random, "blocks": (rng.permutation(ids.max() + 1) % 5)[ids]}


def main():
    wanted = sys.argv[2:] or ["all", "random", "blocks"]
    everything = saved_fit("all", 0, np.arange(len(y)), START)
    print(f"{case} all: N={len(y)} M={len(everything['weights'])} sd {np.sqrt(everything['variance']):.2f} "
          f"l {everything['lengthscales'].round(3)} scale {everything['scale']:.3f} shape {everything['shape']:.3f} "
          f"evidence {everything['log_evidence']:.1f} converged {everything['converged']} "
          f"evals {everything['evaluations']} {everything['seconds']:.0f} s", flush=True)  # fmt: skip
    for split, fold in folds().items():
        path = FITS / f"{case}.{split}.predictions.csv"
        if split not in wanted:
            continue
        if not path.exists():
            out = {
                k: np.zeros(len(y))
                for k in (
                    "gp",
                    "log_score",
                    "latent_variance",
                    "near12",
                    "near50",
                    "training_mean",
                )
            }
            for part in range(5):
                train, test = np.flatnonzero(fold != part), np.flatnonzero(fold == part)
                # the search starts at the settings of the fit to every row, to save time
                saved = saved_fit(split, part, train, everything["search_vector"])
                (
                    out["gp"][test],
                    out["log_score"][test],
                    out["latent_variance"][test],
                ) = judge(saved, test)
                out["near12"][test], out["near50"][test] = (
                    nearest(train, test, 12),
                    nearest(train, test, 50),
                )
                out["training_mean"][test] = (
                    y[train].sum() / area[train].sum() * area[test]
                )
            keep = [
                c
                for c in (
                    "cycle",
                    "satellite_pass",
                    "year",
                    "longitude",
                    "latitude",
                    "raw_passes_checks",
                )
                if c in table
            ]
            pd.concat(
                [table[keep], pd.DataFrame({"fold": fold, "observed": y, **out})],
                axis=1,
            ).round(5).to_csv(path, index=False)
        t = pd.read_csv(path)
        ok = t.raw_passes_checks == 1 if column == "raw_cm" else np.ones(len(t), bool)
        error = {
            k: np.sqrt(np.mean((t[k] - t.observed)[ok] ** 2))
            for k in ("gp", "near12", "near50", "training_mean")
        }
        print(
            f"  {split:7s} RMSE "
            + " ".join(f"{k} {v:.4f}" for k, v in error.items())
            + f" | log score {t.log_score[ok].mean():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
