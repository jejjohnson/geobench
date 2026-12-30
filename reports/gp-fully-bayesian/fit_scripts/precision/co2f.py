import sys

sys.path.insert(0, "/mnt/project-files/fully-bayesian-gp/forms/")
from common import *
import time, pyrox_lgm as lgm, gaussx_infer
from scipy.optimize import minimize

t, y, ts, yte, m, s = co2()
tt = np.concatenate([np.asarray(t), np.asarray(ts)])
n = len(tt)
idx = np.arange(n)
H = lambda v: jnp.stack(
    [
        jnp.ones(len(v)),
        jnp.cos(2 * jnp.pi * v),
        jnp.sin(2 * jnp.pi * v),
        jnp.cos(4 * jnp.pi * v),
        jnp.sin(4 * jnp.pi * v),
    ],
    1,
)
H0, H1 = H(t), H(ts)
P = lgm.LGMPrior((lgm.RW2(n, name="trend"), lgm.AR1(n, name="ar")))
spec = P.theta_spec()
d = {"y": jnp.asarray(y), "trend": idx[:545], "ar": idx[:545]}
A = P.projector(d)
LAM = lgm.FixedEffects(("a",)).prior_precision
print("lam", LAM)
U = lambda u: ({k: spec[k][1](u[i]) for i, k in enumerate(spec)}, jnp.exp(u[-1]))


def beta(u):
    th, nv = U(u)
    L = lambda b: P.log_marginal(th, d | {"offset": H0 @ b}, nv, projector=A)
    z = jnp.zeros(5)
    g = jax.grad(L)
    l0, b = jax.value_and_grad(L)(z)
    C = -jax.vmap(lambda e: g(e) - b)(jnp.eye(5)) + LAM * jnp.eye(5)
    C = (C + C.T) / 2
    F = jnp.linalg.cholesky(C)
    bb = jax.scipy.linalg.cho_solve((F, True), b)
    return l0 + 0.5 * b @ bb - jnp.sum(jnp.log(jnp.diag(F))) + 2.5 * jnp.log(LAM), bb, F


ev = jax.jit(lambda u: beta(u)[0])
u0 = jnp.array([3.77688677, 7.18551315, 2.8457594, -9.35646934])
print(ev(u0))
lp = lambda u: (
    beta(u)[0]
    + sum(
        spec[k][0].log_prob(spec[k][1](u[i]))
        + spec[k][1].log_abs_det_jacobian(u[i], spec[k][1](u[i]))
        for i, k in enumerate(spec)
    )
    + lgm.Gaussian().theta_spec()["prec"][0].log_prob(jnp.exp(-u[-1]))
    - u[-1]
)
vg = jax.jit(jax.value_and_grad(lp))
jax.block_until_ready(vg(u0))
t0 = time.time()
[jax.block_until_ready(vg(u0 + 1e-3 * i)) for i in range(5)]
print("eval+grad", (time.time() - t0) / 5, flush=True)


@jax.jit
def pred(u):
    th, nv = U(u)
    _, bb, F = beta(u)
    new = {"trend": idx[545:], "ar": idx[545:]}
    mu = lambda b: P.condition(th, d | {"offset": H0 @ b}, nv, projector=A).predict(
        new | {"offset": H1 @ b}, include_noise=True
    )
    a, v = mu(bb)
    J = jax.jacfwd(lambda b: mu(b)[0])(bb)
    W = jax.scipy.linalg.solve_triangular(F, J.T, lower=True)
    return a, v + (W**2).sum(0)


if __name__ == "__main__":
    t0 = time.time()
    r = minimize(
        lambda u: [-np.asarray(z, float) for z in vg(jnp.asarray(u))],
        u0,
        jac=True,
        method="L-BFGS-B",
    )
    us = jnp.asarray(r.x)
    T = time.time() - t0
    print("mode", us, U(us), r.fun, "nfev", r.nfev, "T", T)
    a, v = pred(us)
    print("EB", rmse_nlpd(a, v, yte, m, s), flush=True)
    t0 = time.time()
    E5 = 1e-3 * np.eye(4)
    hs = np.array(
        [(np.asarray(vg(us + e)[1]) - np.asarray(vg(us - e)[1])) / 2e-3 for e in E5]
    )
    hs = jnp.asarray((hs + hs.T) / 2)
    print("H", time.time() - t0, flush=True)
    pts, lw = gaussx_infer.theta_design(
        lambda u: vg(u)[0], us, method="ccd", hessian=hs
    )
    w = np.exp(np.asarray(lw) - np.logaddexp.reduce(np.asarray(lw)))
    print(len(pts), w.round(3))
    q = [pred(p) for p in pts]
    print("CCD", time.time() - t0)
    from scipy.special import logsumexp

    MU = np.array([a for a, _ in q]) * s + m
    V = np.array([b for _, b in q]) * s * s
    pm = w @ MU
    print(
        "CCD rmse",
        np.sqrt(np.mean((pm - yte) ** 2)),
        "nlpd",
        -logsumexp(
            np.log(w)[:, None]
            - 0.5 * np.log(2 * np.pi * V)
            - 0.5 * (yte - MU) ** 2 / V,
            axis=0,
        ).mean(),
        flush=True,
    )
    np.savez(
        "out/co2.npz",
        pts=pts,
        w=w,
        mu=MU,
        var=V,
        eb=np.asarray(a) * s + m,
        ebv=np.asarray(v) * s * s,
        mode=us,
        sd=np.sqrt(np.diag(np.linalg.inv(-hs))),
        t=np.asarray(ts),
        yte=yte,
    )
    import numpyro, numpyro.distributions as dist, optax
    from numpyro.infer import SVI, Trace_ELBO, init_to_value
    from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal

    def model():
        u = numpyro.sample(
            "u", dist.ImproperUniform(dist.constraints.real_vector, (), (4,))
        )
        numpyro.factor("p", lp(u))

    for nm, G in (("mf", AutoNormal), ("fr", AutoMultivariateNormal)):
        t0 = time.time()
        g = G(model, init_loc_fn=init_to_value(values={"u": us}), init_scale=0.1)
        r = SVI(
            model,
            g,
            optax.adam(optax.cosine_decay_schedule(0.02, 1500)),
            Trace_ELBO(num_particles=1),
        ).run(jr.key(0), 1500, progress_bar=False)
        jax.block_until_ready(r.losses)
        T = time.time() - t0
        uu = g.sample_posterior(jr.key(1), r.params, sample_shape=(50,))["u"]
        q = [pred(p) for p in uu]
        MM = np.array([a for a, _ in q]) * s + m
        VV = np.array([b for _, b in q]) * s * s
        X = g.sample_posterior(jr.key(2), r.params, sample_shape=(4000,))["u"]
        print(
            nm,
            "T",
            T,
            "rmse",
            np.sqrt(np.mean((MM.mean(0) - yte) ** 2)),
            "nlpd",
            -(
                logsumexp(
                    -0.5 * np.log(2 * np.pi * VV) - 0.5 * (yte - MM) ** 2 / VV, axis=0
                )
                - np.log(50)
            ).mean(),
            "u q",
            np.quantile(X, [0.05, 0.5, 0.95], axis=0).round(2).tolist(),
            flush=True,
        )
        np.savez(f"out/co2_{nm}.npz", mu=MM, var=VV, u=X)
    for i, p in enumerate(pts):
        print(
            i,
            w[i].round(3),
            {k: float(v) for k, v in U(p)[0].items()},
            float(jnp.sqrt(U(p)[1])) * s,
            np.sqrt(np.mean((MU[i] - yte) ** 2)),
        )
