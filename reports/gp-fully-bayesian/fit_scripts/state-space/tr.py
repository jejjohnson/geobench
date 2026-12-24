from base import *

T = rd("transport")
H0 = th0("transport")
T0 = dict(
    fast_sd=2.0,
    fast_ell=5.0,
    slow_sd=2.0,
    slow_ell=60.0,
    wave_sd=1.0,
    wave_ell=1.0,
    noise=0.1,
)
W = sys.argv[1]
full = W.startswith("full")
i = T.date.searchsorted("2010-01-01")
j = T.date.searchsorted("2013-01-01")
sl = slice(None) if full else slice(i, j)
t = jnp.asarray(T.t.values[sl], float)
y = T.y.values[sl]
mk = jnp.asarray(~np.isnan(y))
yy = jnp.asarray(np.nan_to_num(y))
print(W, len(y), int(mk.sum()), flush=True)


def model():
    h = {k: numpyro.sample(k, dist.LogNormal(jnp.log(v), 1.0)) for k, v in T0.items()}
    b = numpyro.sample("level", dist.Normal(32.0, 5.0))
    markov_gp_factor(
        "y",
        MarkovGPPrior(tsde(h), t, mean_fn=lambda s: 0.0 * s + b),
        yy,
        h["noise"] ** 2,
        mask=mk,
    )


iv = {k: jnp.asarray(H0[k]) for k in [*T0, "level"]}
K = list(iv)


def rep(n, P, **e):
    print(n, {k: q(P[k]) for k in K}, e, flush=True)
    np.savez(f"g_{W}_{n}.npz", **{k: np.asarray(P[k]) for k in K})


if W == "winnuts":
    s = time.time()
    mc = MCMC(
        NUTS(model, init_strategy=init_to_value(values=iv)),
        num_warmup=300,
        num_samples=500,
        progress_bar=False,
    )
    mc.run(jr.key(1), extra_fields=("num_steps", "diverging"))
    S = mc.get_samples()
    e = mc.get_extra_fields()
    rep(
        "nuts",
        S,
        sec=round(time.time() - s),
        div=int(e["diverging"].sum()),
        steps=float(e["num_steps"].mean()),
        ess={
            k: round(float(v["n_eff"]))
            for k, v in numpyro.diagnostics.summary({k: S[k][None] for k in K}).items()
        },
    )
elif W == "winml":

    def m2():
        h = {
            k: numpyro.param(k, iv[k], constraint=dist.constraints.positive) for k in T0
        }
        b = numpyro.param("level", iv["level"])
        markov_gp_factor(
            "y",
            MarkovGPPrior(tsde(h), t, mean_fn=lambda s: 0.0 * s + b),
            yy,
            h["noise"] ** 2,
            mask=mk,
        )

    s = time.time()
    r = SVI(m2, lambda: None, optax.adam(0.02), Trace_ELBO()).run(
        jr.key(0), 1000, progress_bar=False
    )
    jax.block_until_ready(r.params)
    rep(
        "ml",
        {k: v[None] for k, v in r.params.items()},
        sec=round(time.time() - s),
        lz=-float(r.losses[-1]),
    )
else:
    n = 1000
    G = AutoNormal if W.endswith("mf") else AutoMultivariateNormal
    s = time.time()
    g = G(model, init_loc_fn=init_to_value(values=iv), init_scale=0.05)
    r = SVI(
        model, g, optax.adam(optax.cosine_decay_schedule(0.02, n, 0.05)), Trace_ELBO()
    ).run(jr.key(2), n, progress_bar=False)
    jax.block_until_ready(r.params)
    rep(
        W[-2:],
        g.sample_posterior(jr.key(3), r.params, sample_shape=(4000,)),
        sec=round(time.time() - s),
        elbo=[-float(jnp.mean(r.losses[a : a + 100])) for a in (400, 700, n - 100)],
    )
