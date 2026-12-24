from base import *

R = rd("wet_day")
H0 = th0("wet_day")
R0 = dict(fast_sd=1.0, fast_ell=5.0, wave_sd=1.0, wave_ell=1.0)
W = sys.argv[1]
i = R.date.searchsorted("2009-01-01")
j = R.date.searchsorted("2011-01-01")
sl = slice(None) if W == "full" else slice(i, j)
t = jnp.asarray(R.t.values[sl], float)
y = R.y.values[sl]
mk = jnp.asarray(~np.isnan(y))
yy = jnp.asarray(np.nan_to_num(y))
print(W, len(y), int(mk.sum()), "wet", yy.sum(), flush=True)
bern = px.BernoulliLikelihood()


def pr():
    h = {k: numpyro.sample(k, dist.LogNormal(jnp.log(v), 1.0)) for k, v in R0.items()}
    return h, numpyro.sample("level", dist.Normal(-2.0, 2.0))


pri = lambda h, b: MarkovGPPrior(rsde(h), t, mean_fn=lambda s: 0.0 * s + b)


def lapm():
    h, b = pr()
    markov_laplace_factor(
        "y", pri(h, b), bern, yy, strategy=LaplaceMarkovInference(), mask=mk
    )


def joint():
    h, b = pr()
    f = markov_gp_innovations_sample("f", pri(h, b), sqrt="eigh")
    numpyro.sample("obs", dist.Bernoulli(logits=f).mask(mk), obs=yy)


iv = {k: jnp.asarray(H0[k]) for k in [*R0, "level"]}
K = list(iv)


def rep(n, P, **e):
    print(n, {k: q(P[k]) for k in K if k in P}, e, flush=True)
    np.savez(
        f"r_{W}.npz",
        **{k: np.asarray(P[k]) for k in K if k in P},
        **{k: v for k, v in EX.items()},
    )


EX = {}
if W in ("lap", "joint"):
    m = dict(lap=lapm, joint=joint)[W]
    s = time.time()
    mc = MCMC(
        NUTS(m, init_strategy=init_to_value(values=iv)),
        num_warmup=300,
        num_samples=500 if W == "joint" else 300,
        progress_bar=False,
    )
    mc.run(jr.key(1), extra_fields=("num_steps", "diverging"))
    S = mc.get_samples()
    e = mc.get_extra_fields()
    if W == "joint":
        p = np.asarray(jax.nn.sigmoid(S["f"]))
        EX = dict(
            p=p.mean(0), lo=np.percentile(p, 5, axis=0), hi=np.percentile(p, 95, axis=0)
        )
    rep(
        W,
        S,
        sec=round(time.time() - s),
        div=int(e["diverging"].sum()),
        steps=float(e["num_steps"].mean()),
        ess={
            k: round(float(v["n_eff"]))
            for k, v in numpyro.diagnostics.summary({k: S[k][None] for k in K}).items()
        },
    )
if W == "full":
    n = 300
    s = time.time()
    g = AutoMultivariateNormal(
        lapm, init_loc_fn=init_to_value(values=iv), init_scale=0.05
    )
    r = SVI(
        lapm, g, optax.adam(optax.cosine_decay_schedule(0.02, n, 0.05)), Trace_ELBO()
    ).run(jr.key(2), n, progress_bar=False)
    rep(
        "fr",
        g.sample_posterior(jr.key(3), r.params, sample_shape=(4000,)),
        sec=round(time.time() - s),
        elbo=[-float(jnp.mean(r.losses[a : a + 50])) for a in (0, 150, 250)],
    )
if W == "sparse":
    M = int(sys.argv[2])
    NS = int(sys.argv[3])
    Z = jnp.linspace(float(t[0]), float(t[-1]), M)

    def model():
        h = {
            k: numpyro.param(k, iv[k], constraint=dist.constraints.positive)
            for k in ("fast_sd", "fast_ell")
        }
        b = numpyro.param("level", iv["level"])
        mu = numpyro.param("u_mean", jnp.zeros(M))
        L = numpyro.param(
            "u_tril", 0.3 * jnp.eye(M), constraint=dist.constraints.lower_cholesky
        )
        lik = px.DistLikelihood(
            lambda f, th, d: dist.Bernoulli(logits=f + th["b"]), theta={"b": b}
        )
        sparse_markov_factor(
            "elbo",
            SparseMarkovGPPrior(
                MaternSDE(h["fast_sd"] ** 2, h["fast_ell"], order=0), Z
            ),
            px.WhitenedGuide(mu, L),
            lik,
            t[mk],
            yy[mk],
            integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
        )

    s = time.time()
    r = SVI(
        model,
        lambda: None,
        optax.adam(optax.cosine_decay_schedule(0.02, NS, 0.05)),
        Trace_ELBO(),
    ).run(jr.key(0), NS, progress_bar=False)
    W = f"sparse{M}"
    rep(
        "sparse",
        {k: v[None] for k, v in r.params.items() if k in K},
        sec=round(time.time() - s),
        elbo=-float(r.losses[-1]),
    )
if W == "lapfr":
    n = 1000
    s = time.time()
    g = AutoMultivariateNormal(
        lapm, init_loc_fn=init_to_value(values=iv), init_scale=0.05
    )
    r = SVI(
        lapm, g, optax.adam(optax.cosine_decay_schedule(0.02, n, 0.05)), Trace_ELBO()
    ).run(jr.key(2), n, progress_bar=False)
    jax.block_until_ready(r.params)
    rep(
        "fr",
        g.sample_posterior(jr.key(3), r.params, sample_shape=(4000,)),
        sec=round(time.time() - s),
        elbo=[-float(jnp.mean(r.losses[a : a + 100])) for a in (0, 500, 900)],
    )
