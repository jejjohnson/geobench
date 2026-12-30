import sys
from base import *
import pyrox_gp as px, gaussx_infer

w = sys.argv[1]
KS = KEYS[:4]
B0 = lambda x: basis(x, BOX)
x = jnp.asarray(XY[WIN])
r = jnp.asarray(rain[WIN])
P = B0(x)
if w == "joint":

    def m():
        h = prior(False)
        wt = numpyro.sample("w", dist.Normal(0, 1).expand([243]).to_event(1))
        numpyro.sample("obs", dist.Bernoulli(logits=P @ (amp(h, BOX) * wt)), obs=r)

    t = time.time()
    mc = MCMC(NUTS(m), num_warmup=400, num_samples=700, progress_bar=False)
    mc.run(jr.key(3), extra_fields=("num_steps", "diverging"))
    S = mc.get_samples()
    e = mc.get_extra_fields()
    print(
        "joint",
        {k: q(S[k]) for k in KS},
        "div",
        int(e["diverging"].sum()),
        "steps",
        int(e["num_steps"].sum()),
        round(time.time() - t, 1),
        {
            k: round(float(numpyro.diagnostics.summary({k: S[k][None]})[k]["n_eff"]))
            for k in KS
        },
        flush=True,
    )
    pj = jax.lax.map(
        lambda a: jax.nn.sigmoid(P @ (amp(dict(zip(KS, a[0])), BOX) * a[1])),
        (jnp.stack([S[k] for k in KS], 1), S["w"]),
    ).mean(0)
    t = time.time()
    gd = AutoNormal(m)
    s = SVI(m, gd, optax.adam(0.01), Trace_ELBO(num_particles=4)).run(
        jr.key(1), 3000, progress_bar=False
    )
    S2 = gd.sample_posterior(jr.key(2), s.params, sample_shape=(2000,))
    jax.block_until_ready(S2)
    print("mfvi", {k: q(S2[k]) for k in KS}, round(time.time() - t, 1), flush=True)
    p2 = jax.lax.map(
        lambda a: jax.nn.sigmoid(P @ (amp(dict(zip(KS, a[0])), BOX) * a[1])),
        (jnp.stack([S2[k] for k in KS], 1), S2["w"]),
    ).mean(0)
    print(
        "chance: mf-joint rms,max",
        float(jnp.sqrt(((p2 - pj) ** 2).mean())),
        float(abs(p2 - pj).max()),
        "range",
        float(pj.min()),
        float(pj.max()),
    )
    np.savez(
        "f_rain.npz", p=pj, **{k: S[k] for k in KS}, **{k + "_mf": S2[k] for k in KS}
    )
if w == "lap":
    h = dict(
        level_var=jnp.asarray(9.0),
        var=jnp.asarray(1.4),
        ell_x=jnp.asarray(2.4),
        ell_y=jnp.asarray(1.05),
    )
    t = time.time()
    a = lap(P * amp(h, BOX), r)
    print("waves 242", a[:2], time.time() - t, flush=True)
    G = dict(m=(22, 44), L=BOX["L"])
    b = lap(basis(x, G) * amp(h, G), r)
    print(
        "waves 968",
        b[:2],
        "max chance diff",
        float(abs(jax.nn.sigmoid(a[2]) - jax.nn.sigmoid(b[2])).max()),
        flush=True,
    )
    t = time.time()
    K = ker(h)(x, x) + h["level_var"] + 1e-8 * jnp.eye(len(r))
    c = lap(jnp.linalg.cholesky(K), r)
    print(
        "dense",
        c[:2],
        "max diff",
        float(abs(jax.nn.sigmoid(a[2]) - jax.nn.sigmoid(c[2])).max()),
        time.time() - t,
        flush=True,
    )
if w == "vff":
    R = 2.3
    xs = x / jnp.array([R, 1.0])
    L = (3.0 / R, 3.2)

    def model():
        v = numpyro.param("v", 1.5, constraint=dist.constraints.positive)
        l = numpyro.param("l", 1.0, constraint=dist.constraints.positive)
        pri = px.SparseGPPrior(
            kernel=px.Matern(init_variance=v, init_lengthscale=l, nu=2.5),
            inducing=px.FourierInducingFeatures.init(
                in_features=2, num_basis_per_dim=BOX["m"], L=L
            ),
            jitter=1e-6,
        )
        mu = numpyro.param("u_mean", jnp.zeros(242))
        Lu = numpyro.param(
            "u_tril", 0.1 * jnp.eye(242), constraint=dist.constraints.lower_cholesky
        )
        px.svgp_factor(
            "elbo",
            pri,
            px.WhitenedGuide(mu, Lu),
            px.BernoulliLikelihood(),
            xs,
            r,
            integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
        )

    t = time.time()
    f = SVI(
        model,
        lambda: None,
        optax.adam(optax.cosine_decay_schedule(0.03, 4000, 0.02)),
        Trace_ELBO(),
    ).run(jr.key(1), 4000, progress_bar=False)
    jax.block_until_ready(f.params)
    print(
        "vff",
        -float(f.losses[-1]),
        {k: float(v) for k, v in f.params.items() if v.ndim == 0},
        round(time.time() - t, 1),
        flush=True,
    )
    v, l = float(f.params["Matern.variance"]), float(f.params["Matern.lengthscale"])
    h = dict(
        level_var=jnp.asarray(1e-12),
        var=jnp.asarray(v),
        ell_x=jnp.asarray(R * l),
        ell_y=jnp.asarray(l),
    )
    print("laplace there", lap(P * amp(h, BOX), r)[:2])
if w == "raw":
    k = WIN & ~np.isnan(raw)
    xx = jnp.asarray(XY[k])
    PP = B0(xx)
    yy = jnp.asarray((raw[k] - MU) / SD)
    good = T.raw_passes_checks.values[k] == 1
    s_ = ~np.isnan(sla[k])
    print(
        "n",
        k.sum(),
        "failed",
        (~good).sum(),
        "range",
        np.nanmin(raw[k]),
        np.nanmax(raw[k]),
    )
    out = {}
    ref = np.load("g_win.npz")["ml"]
    hh = dict(zip(KEYS, jnp.asarray(ref)))
    s = amp(hh, BOX)
    kk = WIN & ~np.isnan(sla)
    C = B0(jnp.asarray(XY[kk])) * s
    wc = jnp.linalg.solve(
        jnp.eye(243) + C.T @ C / ref[4], C.T @ jnp.asarray((sla[kk] - MU) / SD) / ref[4]
    )
    clean = PP @ (s * wc) * SD + MU
    for nm in ("gauss", "student"):

        def m():
            h = prior(False)
            sc = numpyro.sample("s", dist.LogNormal(-1.0, 1.0))
            wt = numpyro.sample("w", dist.Normal(0, 1).expand([243]).to_event(1))
            f = numpyro.deterministic("f", PP @ (amp(h, BOX) * wt))
            numpyro.sample(
                "obs",
                dist.StudentT(4.0, f, sc) if nm == "student" else dist.Normal(f, sc),
                obs=yy,
            )

        t = time.time()
        mc = MCMC(
            NUTS(m, target_accept_prob=0.97),
            num_warmup=400,
            num_samples=500,
            progress_bar=False,
        )
        mc.run(jr.key(4), extra_fields=("num_steps", "diverging"))
        S = mc.get_samples()
        e = mc.get_extra_fields()
        f = np.asarray(S["f"]).mean(0) * SD + MU
        d = f - np.asarray(clean)
        print(
            nm,
            {k: q(S[k]) for k in KS},
            "scale cm",
            q(S["s"], SD),
            "div",
            int(e["diverging"].sum()),
            "steps",
            int(e["num_steps"].sum()),
            round(time.time() - t),
            "vs checked map rms,max,mean",
            np.sqrt((d**2).mean()),
            abs(d).max(),
            d.mean(),
            flush=True,
        )
        out[nm] = f
    np.savez(
        "f_raw.npz", clean=np.asarray(clean), xy=XY[k], raw=raw[k], good=good, **out
    )
