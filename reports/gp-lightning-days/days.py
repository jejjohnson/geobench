"""The long column: every day at the pads, with a Kalman filter and smoother as the regression step.

pixi run dvc repro reports/gp-lightning-days/dvc.yaml:days
"""

import json

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pyrox_lgm as lgm
import pyrox_ssm as ps
import scipy.optimize as so
from argminax.solve import laplace_mode
from model import (
    FIRST,
    HERE,
    LAPLACE,
    LIKELIHOOD,
    SEED,
    at_the_pads,
    averaged,
    chain,
    covariance,
    day,
    draws,
    ep,
    fit,
    record,
    season,
    split_rhat,
)


z = record()
y, seen = (jnp.asarray(v) for v in at_the_pads(z))
times = jnp.arange(len(y), dtype=float)
HOW = dict(ep=ep(), laplace=LAPLACE)
whole = {
    k: jax.jit(lambda theta, how=how: fit(theta, times, y, seen, how))
    for k, how in HOW.items()
}


def best(how, start):
    """The settings with the highest evidence of `how`, by Nelder-Mead."""

    def cost(q):
        r = whole[how](jnp.asarray(q))
        return -float(r.log_marginal_approx) if r.converged else 1e6

    r = so.minimize(
        cost,
        start,
        method="Nelder-Mead",
        options=dict(xatol=0.01, fatol=0.01, maxiter=120),
    )
    return r.x, -float(r.fun)


def over_the_settings(theta, step=0.1):
    """INLA's grid on the chain: EP's evidence as the weight of each setting (a flat prior on both logarithms), and the mixed forecast."""
    value = lambda q: whole["ep"](jnp.asarray(q)).log_marginal_approx
    e = step * np.eye(2)
    bend = np.array(
        [
            [
                float(
                    value(theta + e[i] + e[j])
                    - value(theta + e[i] - e[j])
                    - value(theta - e[i] + e[j])
                    + value(theta - e[i] - e[j])
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
    ) / (4 * step**2)
    points, log_w = gi.theta_design(
        value, theta, method="grid", hessian=jnp.asarray(bend)
    )
    w = np.exp(np.asarray(log_w))
    fits = [whole["ep"](q) for q in points]
    assert all(bool(r.converged) for r in fits)
    mixed = sum(
        v * np.asarray(averaged(r.q_mean, r.q_var))
        for v, r in zip(w, fits, strict=True)
    )
    one = np.asarray(averaged(*(lambda r: (r.q_mean, r.q_var))(whole["ep"](theta))))
    scale = np.exp(np.asarray(points))
    mean = w @ scale
    return dict(
        points=len(w),
        mean=mean.tolist(),
        sd=np.sqrt(w @ (scale - mean) ** 2).tolist(),
        moved=float(abs(mixed - one).max()),
        moved_in_holes=float((mixed - one)[~np.asarray(seen)].sum()),
    )


def step_sizes(settings):
    """How many rounds each step size needs, when every site moves in every round."""
    rows = []
    for name, theta in settings.items():
        for damping in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            r = jax.jit(lambda q, d=damping: fit(q, times, y, seen, ep(d)))(
                jnp.asarray(theta)
            )
            rows.append(
                dict(
                    settings=name,
                    step=damping,
                    rounds=int(r.n_iter),
                    settled=bool(r.converged),
                )
            )
        for cap in (1.0, None):
            how = ps.LaplaceMarkovInference(max_step=cap)
            r = jax.jit(lambda q, h=how: fit(q, times, y, seen, h))(jnp.asarray(theta))
            rows.append(
                dict(
                    settings=name,
                    step="newton, capped" if cap else "newton",
                    rounds=int(r.n_iter),
                    settled=bool(r.converged),
                )
            )
    return rows


def three_forms(theta, days=730):
    """The same sites and settings, solved as a dense matrix, a sparse precision and a chain. The season is a known mean here."""
    t, a, ok = times[:days], y[:days], seen[:days]
    beta = jnp.linalg.lstsq(season(times), whole["ep"](jnp.asarray(theta)).q_mean)[0]
    r = fit(theta, t, a, ok, ps.LaplaceMarkovInference(tol=1e-10), beta)
    nat, lam = r.site_nat1[ok], r.site_nat2[ok]
    mean = season(t) @ beta
    K = covariance(theta, t) - 100.0 * season(t) @ season(t).T
    dense = gi.site_posterior(
        mean[ok],
        lx.MatrixLinearOperator(K[ok][:, ok], lx.positive_semidefinite_tag),
        nat,
        lam,
    )
    weather = lgm.MarkovGP(ps.MaternSDE(1.0, 1.0, order=1), t, name="weather")
    model = lgm.LGMPrior((weather,))
    size, memory = np.exp(np.asarray(theta))
    table = dict(
        y=np.asarray(a)[np.asarray(ok)],
        weather=np.flatnonzero(np.asarray(ok)),
        offset=np.asarray(mean)[np.asarray(ok)],
    )
    go = jax.jit(
        lambda step, most: laplace_mode(
            prior,
            likelihood,
            projector=A,
            offset=shift,
            damping=step,
            max_iter=most,
            tol=1e-12,
        ),
        static_argnums=(0, 1),
    )
    prior, likelihood = (
        model.latent_prior({"weather.range_sigma": jnp.array([2 * memory, size])}),
        lgm.Bernoulli().build(jnp.asarray(table["y"]), {}, table),
    )
    A, shift = model.projector(table), jnp.asarray(table["offset"])
    sparse = go(0.5, 200)
    assert bool(sparse.converged)
    sm = A.mv(sparse.mode) + shift
    sv = jnp.diag(
        A.as_matrix() @ jax.vmap(sparse.posterior.covariance().mv)(A.as_matrix()).T
    )
    newton = [
        dict(step=step, rounds=int(q.n_iter), settled=bool(q.converged))
        for step in (1.0, 0.9, 0.7, 0.5, 0.3)
        for q in [go(step, 200)]
    ]
    worst = int(abs(A.mv(go(1.0, 200).mode) + shift - sm).argmax())
    swing = {
        str(step): [float(shift[worst])]
        + [float(A.mv(go(step, n).mode)[worst] + shift[worst]) for n in range(1, 25)]
        for step in (1.0, 0.5)
    }
    f = dense.mean
    sign = 2 * a[ok] - 1
    inside = jnp.eye(int(ok.sum())) + jnp.sqrt(lam)[:, None] * K[ok][:, ok] * jnp.sqrt(
        lam
    )
    score = (
        jax.nn.log_sigmoid(sign * f).sum()
        - 0.5 * dense.weights @ (f - mean[ok])
        - 0.5 * jnp.linalg.slogdet(inside)[1]
    )
    gap = lambda a, b: float(abs(np.asarray(a) - np.asarray(b)).max())
    return dict(
        newton=newton, swing=swing, swing_top=float(sm[worst]), days=int(ok.sum()), evidence=dict(dense=float(score), sparse=float(sparse.log_marginal), chain=float(r.log_marginal_approx)),
        mean=dict(sparse=gap(sm, f), chain=gap(r.q_mean[ok], f)), variance=dict(sparse=gap(sv, dense.variance()), chain=gap(r.q_var[ok], dense.variance())),
    )  # fmt: skip


def one_year(theta, year=2010):
    """Laplace, EP and exact draws on one year, at the same settings and with the season as a known mean."""
    days = slice(day(year, 1), day(year + 1, 1))
    beta = jnp.linalg.lstsq(season(times), whole["ep"](jnp.asarray(theta)).q_mean)[0]
    t, a, ok = times[days], y[days], seen[days]
    assert bool(ok.all()), "a day without a file"
    mean, K = season(t) @ beta, covariance(theta, t) - 100.0 * season(t) @ season(t).T
    ways = {k: fit(theta, t, a, ok, how, beta) for k, how in HOW.items()}
    sites = ways["ep"].site_nat1, ways["ep"].site_nat2
    score = lambda f: jax.nn.log_sigmoid((2 * a - 1) * f).sum()
    chains = jnp.stack(
        [
            draws(k, mean, K, *sites, score, mean)
            for k in jax.random.split(jax.random.key(SEED), 4)
        ]
    )
    flat = np.asarray(chains.reshape(-1, len(t)))
    chance = jax.nn.sigmoid(chains).reshape(-1, len(t)).mean(0)
    said = dict(rhat=split_rhat(chains))
    keep = dict(
        year_exact=flat.mean(0), year_exact_sd=flat.std(0), year_chance=chance, year_y=a
    )
    for k, r in ways.items():
        p = averaged(r.q_mean, r.q_var)
        said[k] = dict(
            off=float(np.sqrt(((np.asarray(r.q_mean) - flat.mean(0)) ** 2).mean())),
            width=float((np.sqrt(np.asarray(r.q_var)) / flat.std(0)).mean()),
            chance=float(abs(p - chance).max()),
        )
        keep |= {
            f"year_{k}": r.q_mean,
            f"year_{k}_sd": jnp.sqrt(r.q_var),
            f"year_{k}_chance": p,
        }
    return said, keep


def the_holes(theta):
    """Days without a file: what the chain says, what the airfield heard, and the count of each year."""
    r = whole["ep"](jnp.asarray(theta))
    p, hole, thunder = (
        np.asarray(averaged(r.q_mean, r.q_var)),
        ~np.asarray(seen),
        z["thunder"],
    )
    beta = jnp.linalg.lstsq(season(times), r.q_mean)[0]
    usual = np.asarray(jax.nn.sigmoid(season(times) @ beta))
    known = hole & (thunder >= 0)
    rows = []
    for year in range(1987, 2026):
        days = np.arange(day(year, 1), day(year + 1, 1))
        gone = days[hole[days]]
        row = dict(
            year=year,
            struck=int(np.asarray(y)[days][~hole[days]].sum()),
            holes=len(gone),
            expected=float(p[gone].sum()),
            sd=0.0,
        )
        if len(gone):
            # joint draws in the holes, from the sites and the season of the whole record and a dense matrix of this year
            ok = days[~hole[days]]
            here = times[jnp.asarray(np.r_[ok, gone])]
            both, mean = (
                covariance(theta, here) - 100.0 * season(here) @ season(here).T,
                season(here) @ beta,
            )
            K, C, D = (
                both[: len(ok), : len(ok)],
                both[len(ok) :, : len(ok)],
                both[len(ok) :, len(ok) :],
            )
            seat = gi.site_posterior(
                mean[: len(ok)],
                lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag),
                r.site_nat1[ok],
                r.site_nat2[ok],
            )
            S = D - C @ jnp.linalg.solve(K + jnp.diag(1 / r.site_nat2[ok]), C.T)
            f = (
                mean[len(ok) :]
                + C @ seat.weights
                + jax.random.normal(jax.random.key(year), (20000, len(gone)))
                @ jnp.linalg.cholesky(S + 1e-8 * jnp.eye(len(gone))).T
            )
            total = (
                jax.random.uniform(jax.random.key(year + 1), f.shape)
                < jax.nn.sigmoid(f)
            ).sum(1)
            assert abs(float(total.mean()) - row["expected"]) < 0.3, (
                "the draws and the smoother disagree"
            )
            row |= dict(
                expected=float(total.mean()),
                sd=float(total.std()),
                low=int(np.quantile(total, 0.025)),
                high=int(np.quantile(total, 0.975)),
            )
            row |= dict(
                airfield=int((thunder[gone] == 1).sum()),
                airfield_open=int((thunder[gone] >= 0).sum()),
            )
        rows.append(row)
    score = lambda q: float(
        np.log(np.where(thunder[known] == 1, q[known], 1 - q[known])).mean()
    )
    both = np.asarray(seen) & (thunder >= 0)
    table = [
        [int(((np.asarray(y)[both] == a) & (thunder[both] == b)).sum()) for b in (0, 1)]
        for a in (0, 1)
    ]
    groups = [
        dict(
            low=a,
            high=b,
            n=int(m.sum()),
            said=float(p[m].mean()),
            thunder=float(thunder[m].mean()),
        )
        for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01))
        for m in [known & (p >= a) & (p < b)]
        if m.any()
    ]
    judged = dict(
        holes=int(hole.sum()),
        judged=int(known.sum()),
        heard=int((thunder[known] == 1).sum()),
        expected=float(p[known].sum()),
        season=float(usual[known].sum()),
        agree=table,
        groups=groups,
        log_chain=score(p),
        log_season=score(usual),
    )
    return (
        judged,
        rows,
        dict(
            mean=r.q_mean, sd=jnp.sqrt(r.q_var), chance=p, season=season(times) @ beta
        ),
    )


if __name__ == "__main__":
    said = dict(
        days=len(y),
        seen=int(seen.sum()),
        yes=int(y[seen].sum()),
        first=str(FIRST),
        best={},
    )
    for how in HOW:
        theta, value = best(how, [1.0, 0.3])
        said["best"][how] = dict(
            theta=theta.tolist(),
            size=float(np.exp(theta[0])),
            memory=float(np.exp(theta[1])),
            evidence=value,
        )
        print(how, said["best"][how], flush=True)
    for order in (0, 2):
        go = jax.jit(
            lambda q, o=order: chain(q, times, order=o).condition_nongauss(
                LIKELIHOOD, y, strategy=ep(), mask=seen
            )
        )
        cost = lambda q, go=go: (
            lambda r: -float(r.log_marginal_approx) if r.converged else 1e6
        )(go(jnp.asarray(q)))
        r = so.minimize(
            cost,
            [1.6, 0.7] if order == 0 else [1.3, 0.1],
            method="Nelder-Mead",
            options=dict(xatol=0.02, fatol=0.02, maxiter=90),
        )
        said["best"][f"ep, order {order}"] = dict(
            size=float(np.exp(r.x[0])),
            memory=float(np.exp(r.x[1])),
            evidence=-float(r.fun),
        )
        print(order, said["best"][f"ep, order {order}"], flush=True)
    theta, other = (jnp.asarray(said["best"][k]["theta"]) for k in ("ep", "laplace"))
    said["steps"] = step_sizes(dict(ep=theta, laplace=other))
    print(said["steps"], flush=True)
    said["forms"] = three_forms(theta)
    print(said["forms"], flush=True)
    said["year"], arrays = one_year(theta)
    print(said["year"], flush=True)
    said["holes"], said["years"], path = the_holes(theta)
    print(said["holes"], *said["years"], sep="\n", flush=True)
    said["grid"] = over_the_settings(theta)
    print(said["grid"], flush=True)
    (HERE / "fits/days.json").write_text(json.dumps(said, indent=1) + "\n")
    np.savez_compressed(
        HERE / "fits/days.npz", **{k: np.asarray(v) for k, v in (arrays | path).items()}
    )
