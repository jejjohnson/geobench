"""python run.py <case: sst wet sstw wetw> <mode: ccd grid auto mf fr nuts joint sla gauss>"""

from base import *
import optax
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal
from numpyro.infer import init_to_value

c, mode = sys.argv[1:3]
WB = (-1200, -300, -700, 200) if len(sys.argv) < 4 else eval(sys.argv[3])
k = {
    "sst": lambda: make("sst"),
    "wet": lambda: make("wet"),
    "sstw": lambda: make("sst", (-100, 200, 0, 300), 15, 75),
    "wetw": lambda: make("wet", WB),
}[c]()
M, d, A = k["M"], k["d"], k["A"]
SST = c[:3] == "sst"
spec = M.theta_spec()
big = c in ("sst", "wet")
print(c, mode, len(k["y"]), k["shape"], flush=True)


def model():
    h = {n: numpyro.sample(n, p) for n, (p, _) in spec.items()}
    if SST:
        lgm.lgm_factor("y", M.prior, h, d, 1 / h["lik.prec"], projector=A)
    else:
        lgm.lgm_laplace_factor("y", M.prior, h, lgm.Bernoulli(), d, projector=A)


start = {
    "field.range_sigma": jnp.array([300.0, 3.2]) if SST else jnp.array([470.0, 6.2])
} | ({"lik.prec": jnp.array(47.0)} if SST else {})


def out(s, **kw):
    r = np.asarray(s["field.range_sigma"])
    z = dict(range=r[:, 0], sigma=r[:, 1])
    if SST:
        z["noise"] = np.asarray(s["lik.prec"]) ** -0.5
    q = {n: np.quantile(v, [0.05, 0.5, 0.95]).round(3).tolist() for n, v in z.items()}
    print(c, mode, q, kw, flush=True)
    np.savez(f"out/{c}_{mode}.npz", **z, **kw)


t0 = time.time()
if mode in ("ccd", "grid", "auto", "sla", "gauss", "eb"):
    st = {"sla": "sla", "gauss": "gaussian"}.get(mode, "vb")
    it = {"sla": "auto", "gauss": "auto"}.get(mode, mode)
    r = lgm.inla(M, d, integration=it, strategy=st, theta_init=init(k), theta_tol=1e-2)
    s = r.random["field"]
    jax.block_until_ready(s.mean)
    T = time.time() - t0
    print(
        c,
        mode,
        "points",
        len(r.theta_weights),
        {
            n: [np.asarray(v).round(4).tolist() for v in x]
            for n, x in r.hyperpar.items()
        },
        "logml",
        float(r.log_marginal_likelihood),
        "T",
        round(T, 1),
        flush=True,
    )
    th = np.stack(
        [
            np.concatenate([np.ravel(v) for v in M.unflatten(u).values()])
            for u in r.theta_points
        ]
    )
    e = r.linear_predictor
    np.savez(
        f"out/{c}_{mode}.npz",
        mean=s.mean,
        sd=s.sd,
        theta=th,
        u=r.theta_points,
        w=r.theta_weights,
        T=T,
        shape=k["shape"],
        corner=k["corner"],
        h=k["h"],
        centre=k["centre"],
        eta_mean=e.mean,
        eta_sd=e.sd,
        mode=r.theta_mode,
        logml=r.log_marginal_likelihood,
        **{
            "hp_" + n: np.stack([np.asarray(v) for v in x])
            for n, x in r.hyperpar.items()
        },
    )
elif mode in ("mf", "fr"):
    G = (AutoNormal if mode == "mf" else AutoMultivariateNormal)(
        model, init_loc_fn=init_to_value(values=start), init_scale=0.05
    )
    n = 400 if big else 1500
    svi = SVI(
        model,
        G,
        optax.adam(optax.cosine_decay_schedule(0.02, n)),
        Trace_ELBO(num_particles=1 if big else 4),
    )
    r = svi.run(jr.key(0), n, progress_bar=False)
    jax.block_until_ready(r.losses)
    T = time.time() - t0
    s = G.sample_posterior(jr.key(1), r.params, sample_shape=(4000,))
    print("elbo", -float(r.losses[-50:].mean()))
    out(s, T=T, elbo=-float(r.losses[-50:].mean()))
elif mode == "nuts":
    m = MCMC(
        NUTS(model, init_strategy=init_to_value(values=start)),
        num_warmup=300,
        num_samples=700,
        progress_bar=False,
    )
    m.run(jr.key(2), extra_fields=("num_steps", "diverging"))
    s = m.get_samples()
    jax.block_until_ready(s)
    T = time.time() - t0
    x = m.get_extra_fields()
    m.print_summary()
    out(s, T=T, div=int(x["diverging"].sum()), steps=int(x["num_steps"].sum()))
elif mode == "joint":
    from jax.scipy.fft import idctn

    nx, ny = k["shape"]
    H = k["h"]
    lam = (2 - 2 * np.cos(np.pi * np.arange(nx) / nx))[:, None] + (
        2 - 2 * np.cos(np.pi * np.arange(ny) / ny)
    )[None]

    def field(eps, r, sd):
        kap = np.sqrt(8) / r
        tau = 1 / (np.sqrt(4 * np.pi) * kap * sd)
        return idctn(eps / (tau * H * (kap**2 + lam / H**2)), norm="ortho")

    rows, cols, vals = (
        np.asarray(v)
        for v in __import__("pyrox_lgm._assembly", fromlist=["x"]).full_coo(A)
    )
    N = len(k["y"])
    # check: covariance of the draw against Q^-1
    if "check" in sys.argv:
        J = jax.jacobian(lambda e: field(e.reshape(nx, ny), 400.0, 5.0).ravel())(
            jnp.zeros(nx * ny)
        )
        Q = (
            np.asarray(
                M.prior.latent_prior(
                    {"field.range_sigma": jnp.array([400.0, 5.0])}
                ).precision_operator.as_matrix()
            )
            if 0
            else None
        )
        import sys as _s

        _s.path.insert(0, "/home/user/w3/gs")
        from saved_fits import matern

        Q = matern(
            dict(spacing_km=H, shape=np.array([nx, ny])), np.array([400.0, 5.0])
        ).toarray()
        print(
            "check |Q J Jt - I|",
            float(np.abs(Q @ np.asarray(J @ J.T) - np.eye(nx * ny)).max()),
        )

    def joint():
        rs = numpyro.sample("field.range_sigma", spec["field.range_sigma"][0])
        e = numpyro.sample("eps", dist.Normal(0, 1).expand([nx, ny]).to_event(2))
        x = numpyro.deterministic("x", field(e, rs[0], rs[1]))
        eta = jax.ops.segment_sum(vals * x.ravel()[cols], rows, N)
        numpyro.sample("obs", dist.Bernoulli(logits=eta).to_event(1), obs=k["y"])

    m = MCMC(
        NUTS(
            joint,
            init_strategy=init_to_value(
                values={"field.range_sigma": jnp.array([470.0, 6.0])}
            ),
        ),
        num_warmup=500,
        num_samples=700,
        progress_bar=False,
    )
    m.run(jr.key(3), extra_fields=("num_steps", "diverging"))
    s = m.get_samples()
    jax.block_until_ready(s)
    T = time.time() - t0
    x = m.get_extra_fields()
    from numpyro.diagnostics import summary

    q = summary({"r": s["field.range_sigma"][None]})
    print({a: np.asarray(b).tolist() for a, b in q["r"].items()})
    out(
        s,
        T=T,
        div=int(x["diverging"].sum()),
        steps=int(x["num_steps"].sum()),
        xmean=s["x"].mean(0),
        xsd=s["x"].std(0),
    )
print("done", round(time.time() - t0, 1), flush=True)
