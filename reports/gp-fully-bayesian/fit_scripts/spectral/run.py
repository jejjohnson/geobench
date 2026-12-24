import sys
from base import *

w = sys.argv[1]
key = jr.key(0)


def gauss(x, y, g, tag, nuts, n1=2000, part=4):
    out = {}
    t = time.time()
    p = pre(x, y, g)
    jax.block_until_ready(p["G"])
    print(
        tag,
        "N",
        len(y),
        "M",
        len(p["b"]),
        "gram",
        round(time.time() - t, 2),
        flush=True,
    )
    vg = jax.jit(jax.value_and_grad(lambda h: evid(h, p, g)))
    h = {k: jnp.asarray(v) for k, v in P0.items()}
    jax.block_until_ready(vg(h))
    t = time.time()
    [jax.block_until_ready(vg(h)) for _ in range(5)]
    print("grad ms", round(200 * (time.time() - t), 1), flush=True)
    m0 = lambda: numpyro.factor(
        "y",
        evid(
            {
                k: numpyro.param(k, v, constraint=dist.constraints.positive)
                for k, v in P0.items()
            },
            p,
            g,
        ),
    )
    m1 = lambda: numpyro.factor("y", evid(prior(), p, g))
    t = time.time()
    r = SVI(m0, lambda: None, optax.adam(0.02), Trace_ELBO()).run(
        jr.key(0), n1 // 2, progress_bar=False
    )
    jax.block_until_ready(r.params)
    print(
        tag,
        "ML2",
        round(-float(r.losses[-1]), 2),
        {k: round(float(v), 4) for k, v in r.params.items()},
        round(time.time() - t, 1),
        flush=True,
    )
    out["ml"] = np.array([float(r.params[k]) for k in KEYS])
    for a, G in (("mf", AutoNormal), ("fr", AutoMultivariateNormal)):
        t = time.time()
        gd = G(m1, init_loc_fn=init_to_value(values=r.params), init_scale=0.05)
        s = SVI(m1, gd, optax.adam(0.01), Trace_ELBO(num_particles=part)).run(
            jr.key(1), n1, progress_bar=False
        )
        S = gd.sample_posterior(jr.key(2), s.params, sample_shape=(4000,))
        jax.block_until_ready(S)
        print(
            tag,
            a,
            {k: q(S[k]) for k in KEYS},
            "elbo",
            round(-float(s.losses[-50:].mean()), 2),
            round(time.time() - t, 1),
            flush=True,
        )
        out[a] = np.stack([S[k] for k in KEYS], 1)
    if nuts:
        t = time.time()
        mc = MCMC(NUTS(m1), num_warmup=300, num_samples=700, progress_bar=False)
        mc.run(jr.key(3), extra_fields=("num_steps", "diverging"))
        S = mc.get_samples()
        e = mc.get_extra_fields()
        print(
            tag,
            "nuts",
            {k: q(S[k]) for k in KEYS},
            "div",
            int(e["diverging"].sum()),
            "steps",
            int(e["num_steps"].sum()),
            round(time.time() - t, 1),
            {
                k: round(
                    float(numpyro.diagnostics.summary({k: S[k][None]})[k]["n_eff"])
                )
                for k in KEYS
            },
            flush=True,
        )
        out["nuts"] = np.stack([S[k] for k in KEYS], 1)
    np.savez(f"g_{tag}.npz", **out)


ok = ~np.isnan(sla)
y = (sla - MU) / SD
X = jnp.asarray(XY)
if w == "win":
    k = ok & WIN
    gauss(X[k], jnp.asarray(y[k]), BOX, "win", True)
if w == "full":
    gauss(X[ok], jnp.asarray(y[ok]), FULL, "full", False, n1=1200, part=2)
if w == "exact":  # the exact kernel by reweighting the NUTS draws from the waves
    k = ok & WIN
    x = X[k]
    yy = jnp.asarray(y[k])
    Z = np.load("g_win.npz")
    S = Z["nuts"]
    p = pre(x, yy, BOX)
    f = jax.jit(lambda t: dense(dict(zip(KEYS, t)), x, yy))
    e = jax.jit(lambda t: evid(dict(zip(KEYS, t)), p, BOX))
    t = time.time()
    E = np.array([(float(e(s)), float(f(s))) for s in jnp.asarray(S)])
    print("time", time.time() - t)
    d = E[:, 1] - E[:, 0]
    W = np.exp(d - d.max())
    W /= W.sum()
    print(
        "shift mean,sd",
        d.mean(),
        d.std(),
        "ess",
        1 / (W**2).sum(),
        "at ml",
        float(e(jnp.asarray(Z["ml"]))),
        float(f(jnp.asarray(Z["ml"]))),
    )
    np.savez("g_exact.npz", S=S, W=W, E=E)
    print("mean log l", W @ np.log(S), np.log(S).mean(0))
    for g in (
        (3, 6),
        (4, 8),
        (5, 10),
        (6, 12),
        (8, 16),
        (11, 22),
        (14, 28),
        (18, 35),
        (22, 44),
    ):
        G = dict(m=g, L=BOX["L"])
        print(
            g,
            g[0] * g[1],
            float(evid(dict(zip(KEYS, jnp.asarray(Z["ml"]))), pre(x, yy, G), G)),
            flush=True,
        )
