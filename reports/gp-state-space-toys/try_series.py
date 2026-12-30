"""Check that each series suits its likelihood: a state-space GP against a simple rival.

    python try_series.py <case> [split ...]      # a key of CASES, and of its splits

Every fit is saved in fits/<case>.<split>.<fold>.npz as soon as it is done, and a saved
fit is never run again: delete its file to redo it. `saved_fits.py` predicts from the
files with numpy and scipy alone. The split "all" is one fit to every reading.

Needs pyrox-ssm, pyrox-gp, pyrox-xtreme and pandas. Laplace sites (or EP) and the best
single setting of the kernel (MAP). This is a check on the data. It is not the fully
Bayesian treatment of the page.
"""

import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
import pyrox_gp as px
from pyrox_ssm import (
    ExpectationPropagationMarkov,
    LaplaceMarkovInference,
    MarkovGPPrior,
    MaternSDE,
    PeriodicSDE,
    PosteriorLinearizationMarkov,
    QuasiPeriodicSDE,
    SumSDE,
)
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV
from scipy.optimize import minimize
from scipy.stats import genextreme

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
FITS = HERE / "fits"
FITS.mkdir(exist_ok=True)
YEAR = 365.25  # days


def matern(p, name, order):
    return MaternSDE(
        jnp.exp(2 * p[f"{name}_sd"]), jnp.exp(p[f"{name}_ell"]), order=order
    )


def yearly_wave(p, period, harmonics):
    return PeriodicSDE(
        jnp.exp(2 * p["wave_sd"]), jnp.exp(p["wave_ell"]), period, n_harmonics=harmonics
    )


# Each case: file, kernel, likelihood (None: Gaussian, exact), start (natural logs, except
# level and shape), and the widths of the normal priors about the start.
CASES = {
    "transport": dict(
        file="transport",
        kernel=lambda p: SumSDE(
            (matern(p, "fast", 1), matern(p, "slow", 0), yearly_wave(p, YEAR, 2))
        ),
        start=dict(
            fast_sd=0.7,
            fast_ell=1.1,
            slow_sd=0.8,
            slow_ell=3.4,
            wave_sd=0.4,
            wave_ell=0.0,
            noise=-1.2,
            level=31.7,
        ),
    ),
    "wet_day": dict(
        file="wet_day",
        kernel=lambda p: SumSDE((matern(p, "fast", 0), yearly_wave(p, YEAR, 2))),
        lik=lambda p: px.DistLikelihood(lambda f, th, d: dist.Bernoulli(logits=f)),
        start=dict(fast_sd=0.7, fast_ell=1.0, wave_sd=0.0, wave_ell=0.0, level=-2.0),
    ),
    "hot_days": dict(
        file="hot_days",
        kernel=lambda p: SumSDE((matern(p, "slow", 1), matern(p, "fast", 0))),
        lik=lambda p: px.DistLikelihood(lambda f, th, d: dist.Poisson(jnp.exp(f))),
        # fast_ell is fixed at 0.2 years: extra spread from one year to the next
        start=dict(slow_sd=0.0, slow_ell=3.0, fast_sd=-0.7, level=2.0),
    ),
    "heavy_rain": dict(
        file="heavy_rain",
        kernel=lambda p: SumSDE((matern(p, "slow", 1), yearly_wave(p, 1.0, 2))),
        lik=lambda p: px.DistLikelihood(lambda f, th, d: dist.Poisson(jnp.exp(f))),
        start=dict(slow_sd=-1.5, slow_ell=2.0, wave_sd=-0.5, wave_ell=0.0, level=0.0),
    ),
    "hottest": dict(
        file="hottest",
        kernel=lambda p: matern(p, "slow", 1),
        lik=lambda p: px.DistLikelihood(
            lambda f, th, d: GEV(loc=f, scale=th["scale"], shape=th["shape"]),
            theta={"scale": jnp.exp(p["noise"]), "shape": -jax.nn.sigmoid(p["shape"])},
        ),
        start=dict(slow_sd=0.0, slow_ell=3.0, noise=0.3, shape=-1.4, level=36.5),
    ),
    "co2": dict(
        file="co2",
        kernel=lambda p: SumSDE(
            (
                matern(p, "trend", 2),
                QuasiPeriodicSDE(
                    matern(p, "wave", 0),
                    PeriodicSDE(1.0, jnp.exp(p["shape_ell"]), 1.0, n_harmonics=4),
                ),
                matern(p, "medium", 1),
            )
        ),
        start=dict(
            trend_sd=4.0,
            trend_ell=4.2,
            wave_sd=1.0,
            wave_ell=5.0,
            shape_ell=0.3,
            medium_sd=-0.7,
            medium_ell=0.0,
            noise=-1.0,
            level=340.0,
        ),
        widths=dict(level=30.0),
    ),
}
gap = dict(
    file="station_gap",
    kernel=lambda p: SumSDE((matern(p, "slow", 1), matern(p, "fast", 0))),
    start=dict(
        slow_sd=-0.5, slow_ell=4.0, fast_sd=-0.3, fast_ell=0.7, noise=0.0, level=0.2
    ),
)
student = dict(
    gap,
    lik=lambda p: px.DistLikelihood(
        lambda f, th, d: dist.StudentT(4.0, f, th["scale"]),
        theta={"scale": jnp.exp(p["noise"])},
    ),
)
CASES["gap_clean"] = dict(gap, drop_wrong=True)  # the wrong days removed by hand
CASES["gap_gaussian"] = gap
# The kernel and the noise of the clean fit, so that only the likelihood and the method
# differ. A Student-t with 4 degrees of freedom has twice the variance of its scale squared.
FROM_CLEAN = dict(settings_of="gap_clean")
CASES["gap_gaussian_fixed"] = dict(gap, **FROM_CLEAN)
CASES["gap_student_ep"] = dict(
    student, strategy=ExpectationPropagationMarkov(max_iter=200), **FROM_CLEAN
)
CASES["gap_student_pl"] = dict(
    student, strategy=PosteriorLinearizationMarkov(max_iter=200), **FROM_CLEAN
)
CASES["gap_student_laplace"] = dict(
    student, strategy=LaplaceMarkovInference(damping=0.5, max_iter=200), **FROM_CLEAN
)
CASES["hottest_gaussian"] = dict(
    CASES["hottest"],
    lik=None,
    start={k: v for k, v in CASES["hottest"]["start"].items() if k != "shape"},
)

case = sys.argv[1]
spec = CASES[case]
table = pd.read_csv(HERE / "series" / f"{spec['file']}.csv")
t, y = table["t"].to_numpy(float), table["y"].to_numpy(float)
seen = np.isfinite(y)
bad = (
    table["wrong_date"].to_numpy(bool)
    if "wrong_date" in table
    else np.zeros(len(t), bool)
)
filled = jnp.asarray(
    np.where(seen, y, spec["start"]["level"] if spec.get("lik") is None else 1.0)
)
NAMES = list(spec["start"])
START = np.array([spec["start"][n] for n in NAMES])
WIDTH = np.array([spec.get("widths", {}).get(n, 1.5) for n in NAMES])


# --- what is hidden --------------------------------------------------------------------
def blocks(length, share, fold):
    """Blocks of `length` steps that were all measured, up to a share of the readings."""
    rng = np.random.default_rng([length, fold])
    usable, hidden = seen & ~bad, np.zeros(len(t), bool)
    for first in rng.permutation(len(t) - length + 1):
        if hidden.sum() + length > share * usable.sum():
            break
        window = slice(first, first + length)
        if (
            usable[window].all()
            and not hidden[max(first - 1, 0) : first + length + 1].any()
        ):
            hidden[window] = True
    return hidden


def year_folds(fold):  # every year once, in five equal parts
    return (
        np.isin(
            np.arange(len(t)), np.random.default_rng(0).permutation(len(t))[fold::5]
        )
        & seen
    )


daily = {f"blocks{n}": [blocks(n, 0.1, k) for k in range(5)] for n in (1, 10, 30)}
yearly = {
    "random": [year_folds(k) for k in range(5)],
    "decades": [(t // 10 == d) & seen for d in range(192, 202)],
    "future": [(t >= 2010) & seen],
}
SPLITS = {
    "transport": daily,
    "wet_day": {k: daily[k] for k in ("blocks1", "blocks10")},
    "hot_days": yearly,
    "hottest": yearly,
    "hottest_gaussian": yearly,
    "heavy_rain": {"random": yearly["random"], "decades": yearly["decades"]},
    "co2": {"future": [(t >= 1990) & seen]},
}.get(case, {"blocks10": daily["blocks10"]})
SPLITS = {"all": [np.zeros(len(t), bool)], **SPLITS}


# --- the fit ---------------------------------------------------------------------------
def condition(p, mask):
    values = dict(zip(NAMES, p))
    if case == "hot_days":
        values["fast_ell"] = jnp.log(0.2)
    prior = MarkovGPPrior(
        spec["kernel"](values),
        jnp.asarray(t),
        mean_fn=lambda s: jnp.full(s.shape, values["level"]),
    )
    if spec.get("lik") is None:
        return prior, prior.condition(filled, jnp.exp(2 * values["noise"]), mask=mask)
    strategy = spec.get("strategy", LaplaceMarkovInference())
    return prior, prior.condition_nongauss(
        spec["lik"](values), filled, strategy=strategy, mask=mask
    )


@jax.jit
@jax.value_and_grad
def loss(p, mask):
    if spec.get("lik") is None:
        values = dict(zip(NAMES, p))
        prior = MarkovGPPrior(
            spec["kernel"](values),
            jnp.asarray(t),
            mean_fn=lambda s: jnp.full(s.shape, values["level"]),
        )
        evidence = prior.log_marginal(filled, jnp.exp(2 * values["noise"]), mask=mask)
    else:
        evidence = condition(p, mask)[1].log_marginal_approx
    return -evidence + 0.5 * jnp.sum(((p - START) / WIDTH) ** 2)


posterior = eqx.filter_jit(condition)


def search(mask, start):
    def objective(p):
        value, slope = (np.asarray(a, float) for a in loss(jnp.asarray(p), mask))
        return (
            (float(value), slope)
            if np.isfinite(value) and np.isfinite(slope).all()
            else (1e8, np.zeros_like(p))
        )

    # a second start, long and smooth: one start can stop at a poor optimum
    starts = [start]
    if len(t) < 200:
        starts.append(
            start + np.array([1.0 if n == "slow_ell" else 0.0 for n in NAMES])
        )
        starts.append(
            start
            + np.array([{"slow_ell": -1.5, "noise": 0.5}.get(n, 0.0) for n in NAMES])
        )
    options = {"maxiter": 60, "ftol": 1e-8}
    runs = [
        minimize(objective, s, jac=True, method="L-BFGS-B", options=options)
        for s in starts
    ]
    return min(runs, key=lambda run: run.fun)


def saved_fit(split, fold, hidden, start):
    """The fit for one fold: read from its file, or run and written there."""
    path = FITS / f"{case}.{split}.{fold}.npz"
    if not path.exists():
        began = time.time()
        mask = jnp.asarray(seen & ~hidden & ~(bad & spec.get("drop_wrong", False)))
        if "settings_of" in spec:
            with np.load(FITS / f"{spec['settings_of']}.{split}.{fold}.npz") as other:
                best, reached = other["search_vector"].copy(), np.nan
            if "student" in case:
                best[NAMES.index("noise")] -= 0.5 * np.log(2.0)
        else:
            run = search(mask, start)
            best, reached = run.x, run.fun
        prior, post = posterior(jnp.asarray(best), mask)
        F, _, H, _, P_inf = prior.sde_kernel.sde_params()
        values = dict(zip(NAMES, best))
        if spec.get("lik") is None:
            m, P = np.asarray(post.smoothed_means), np.asarray(post.smoothed_covs)
            h = np.asarray(H)[0]
            mean, variance = m @ h + values["level"], np.einsum("i,nij,j->n", h, P, h)
            precision = np.where(mask, np.exp(-2 * values["noise"]), 0.0)
            site, evidence, converged, passes = (
                np.asarray(filled),
                post.log_marginal,
                True,
                1,
            )
        else:
            mean, variance = np.asarray(post.q_mean), np.asarray(post.q_var)
            precision = np.where(mask, post.site_nat2, 0.0)
            site = np.where(
                mask, post.site_nat1 / np.where(mask, post.site_nat2, 1.0), 0.0
            )
            evidence, converged, passes = (
                post.log_marginal_approx,
                post.converged,
                post.n_iter,
            )
        np.savez_compressed(
            path,
            case=case,
            series=spec["file"],
            times=t,
            y=y,
            used=np.asarray(mask),
            hidden=hidden,
            setting_names=NAMES,
            search_vector=best,
            mean_level=values["level"],
            scale=np.exp(values["noise"]) if "noise" in values else np.nan,
            shape=-1 / (1 + np.exp(-values["shape"])) if "shape" in values else np.nan,
            F=np.asarray(F),
            H=np.asarray(H),
            P_inf=np.asarray(P_inf),
            site_value=site,
            site_precision=precision,
            latent_mean=mean,
            latent_variance=np.maximum(variance, 0),
            log_evidence=float(evidence),
            loss=reached,
            converged=bool(converged),
            passes=int(passes),
            seconds=time.time() - began,
        )
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


# --- predictions and rivals ------------------------------------------------------------
nodes, weights = np.polynomial.hermite_e.hermegauss(40)
weights = weights / weights.sum()


def predictive(fit, at):
    """Mean of a new reading, and the log density of the hidden ones."""
    f = fit["latent_mean"][at, None] + np.sqrt(fit["latent_variance"][at, None]) * nodes
    if case == "wet_day":
        d, mean = dist.Bernoulli(logits=f), 1 / (1 + np.exp(-f))
    elif case in ("hot_days", "heavy_rain"):
        d, mean = dist.Poisson(jnp.exp(f)), np.exp(f)
    elif case == "hottest":
        xi, s = float(fit["shape"]), float(fit["scale"])
        frozen = genextreme(-xi, loc=f, scale=s)
        return frozen.mean() @ weights, np.log(frozen.pdf(y[at, None]) @ weights)
    elif "student" in case:
        d, mean = dist.StudentT(4.0, f, float(fit["scale"])), f
    else:  # Gaussian: exact, where quadrature fails for noise much smaller than the spread of f
        spread = np.sqrt(fit["latent_variance"][at] + float(fit["scale"]) ** 2)
        return fit["latent_mean"][at], np.asarray(
            dist.Normal(fit["latent_mean"][at], spread).log_prob(y[at])
        )
    return mean @ weights, np.log(np.exp(np.asarray(d.log_prob(y[at, None]))) @ weights)


def rivals(hidden):
    """Simple answers from the visible readings alone, one column each."""
    known = seen & ~hidden & ~(bad & spec.get("drop_wrong", False))
    out = {"visible_mean": np.full(hidden.sum(), y[known].mean())}
    if case == "transport" or case.startswith("gap"):
        out["line"] = np.interp(t[hidden], t[known], y[known])
    if case in ("transport", "wet_day", "heavy_rain"):
        month = pd.to_datetime(table["date"]).dt.month.to_numpy()
        share = np.array([y[known & (month == m)].mean() for m in range(1, 13)])
        out["month"] = share[month - 1][hidden]
    if (
        case == "wet_day"
    ):  # share of wet days by month and by the nearest visible day each side
        i = np.arange(len(t))
        last = np.maximum.accumulate(np.where(known, i, -1))
        nxt = np.minimum.accumulate(np.where(known, i, len(t))[::-1])[::-1]
        b, a = np.roll(last, 1), np.roll(nxt, -1)
        b[0], a[-1] = -1, len(t)
        ok = (b >= 0) & (a < len(t))
        state = np.where(
            ok, y[np.clip(b, 0, None)] + y[np.clip(a, None, len(t) - 1)], 0
        )
        near = ok & (a - b == 2)
        guess = out["month"].copy()
        for j, k in enumerate(np.flatnonzero(hidden)):
            same = (
                known
                & near
                & (state == state[k])
                & (np.abs((month - month[k] + 6) % 12 - 6) <= 1)
            )
            if near[k]:
                guess[j] = y[same].mean()
        out["neighbour_days"] = guess
    if len(t) < 200:  # the ten nearest visible years
        near = [np.argsort(np.abs(t[known] - s), kind="stable")[:10] for s in t[hidden]]
        out["near_years"] = np.array([y[known][n].mean() for n in near])
    if case == "co2":

        def design(s):
            u = (s - 1974) / 16
            return np.column_stack(
                [u**0, u, u**2]
                + [g(2 * np.pi * k * s) for k in range(1, 5) for g in (np.sin, np.cos)]
            )

        out["curve_and_season"] = (
            design(t[hidden])
            @ np.linalg.lstsq(design(t[known]), y[known], rcond=None)[0]
        )
        # the last visible year again, moved up by the mean growth of the last ten years
        end = t[known][-1]
        growth = np.polyfit(t[known & (t > end - 10)], y[known & (t > end - 10)], 1)[0]
        same_day = end - 1 + (t[hidden] - end) % 1
        out["last_year_and_growth"] = np.interp(
            same_day, t[known], y[known]
        ) + growth * (t[hidden] - same_day)
    return out


def main():
    wanted = sys.argv[2:] or list(SPLITS)
    start = START
    for split in wanted:
        began, parts, fits = time.time(), [], []
        for fold, hidden in enumerate(SPLITS[split]):
            fit = saved_fit(split, fold, hidden, start)
            fits.append(fit)
            if split == "all" or fold == 0:
                start = fit[
                    "search_vector"
                ]  # a warm start only: each fold is searched again
            if hidden.any():
                mean, score = predictive(fit, hidden)
                parts.append(
                    pd.DataFrame(
                        {
                            "date": table["date"][hidden],
                            "fold": fold,
                            "observed": y[hidden],
                            "gp": mean,
                            "latent_mean": fit["latent_mean"][hidden],
                            "latent_sd": np.sqrt(fit["latent_variance"][hidden]),
                            "log_score": score,
                            **rivals(hidden),
                        }
                    )
                )
        settings = " ".join(
            f"{n}={v:.2f}"
            for n, v in zip(
                NAMES, np.median([f["search_vector"] for f in fits], axis=0)
            )
        )
        line = f"{case} {split}: converged {sum(bool(f['converged']) for f in fits)}/{len(fits)} | {settings} | {time.time() - began:.0f} s"
        if parts:
            held = pd.concat(parts)
            held.to_csv(FITS / f"{case}.{split}.predictions.csv", index=False)
            error = {
                c: np.sqrt(np.mean((held[c] - held.observed) ** 2))
                for c in ["gp", *list(rivals(hidden))]
            }
            line += (
                f"\n    n={len(held)} RMSE "
                + " ".join(f"{k} {v:.3f}" for k, v in error.items())
                + f" | log score {held.log_score.mean():.3f}"
            )
            by_fold = held.groupby("fold").apply(
                lambda g: pd.Series(
                    {c: np.sqrt(np.mean((g[c] - g.observed) ** 2)) for c in error}
                ),
                include_groups=False,
            )
            line += "\n    folds where the GP has the lower error: " + " ".join(
                f"{c} {(by_fold.gp < by_fold[c]).sum()}/{len(by_fold)}"
                for c in list(error)[1:]
            )
        print(line, flush=True)


if __name__ == "__main__":
    main()
