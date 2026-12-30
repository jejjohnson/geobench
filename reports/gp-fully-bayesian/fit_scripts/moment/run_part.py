import sys, time

sys.path.insert(0, "/home/user/w/spain")
import tqdm
import numpy as np, jax, jax.numpy as jnp, jax.random as jr, optax, numpyro, numpyro.distributions as dist, pyrox_gp as px

jax.config.update("jax_enable_x64", True)
from numpyro import handlers
from numpyro.infer import SVI, Trace_ELBO, MCMC, NUTS, init_to_median
from numpyro.infer.autoguide import AutoDelta, AutoNormal, AutoMultivariateNormal
import common as C

g = np.load("spain/grid.npz")
EE, NN = np.meshgrid(g["e"], g["n"])
I = g["inside"]
train_x = C.X
y = C.col("mean_high_c")
mu, s = y.mean(), y.std()
train_y = jnp.asarray((y - mu) / s)
test_x = C.scale(EE[I], NN[I], g["h"][I])
w = C.col("wet_day")
have = ~np.isnan(w)
rain_x = C.X[have]
labels = jnp.asarray(w[have])
d = C.col("one_day_high_c")
day_y = jnp.asarray((d - np.median(d)) / d.std())
latent_f = jnp.zeros(149)
sel = [0]
D = np.asarray(((rain_x[:, None] - rain_x[None]) ** 2).sum(-1))
while len(sel) < 40:
    sel.append(int(D[:, sel].min(1).argmax()))
inducing_x = rain_x[np.array(sel)]
sparse_kernel = px.Linear(pyrox_name="ps", init_bias=0.5) + px.Matern(
    pyrox_name="ms", nu=2.5
)


def fx(a):
    return px.Linear(pyrox_name=a + "p", init_variance=1.5, init_bias=1.0) + px.Matern(
        pyrox_name=a + "m", nu=2.5, init_variance=8.0, init_lengthscale=1.3
    )


cvi_kernel = fx("c")
G = globals()
T = {}


def run(i, name):
    t = time.time()
    exec(compile(open(f"snip/{i:02d}.txt").read(), f"snip{i}", "exec"), G)
    T[name] = time.time() - t
    print(f"[{i} {name}] {T[name]:.1f}s", flush=True)


f3 = lambda q: {k: round(float(np.mean(v)), 3) for k, v in q.items()}
import builtins

run(2, "prior")
run(3, "lik")
run(4, "model")
empty_guide = lambda: None
PART = sys.argv[1]
if PART == "vi":
    nuts = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
    t = time.time()
    nuts.run(jr.key(2), extra_fields=("num_steps",))
    theta_draws = nuts.get_samples()
    print(
        "NUTS one chain",
        time.time() - t,
        "steps",
        float(nuts.get_extra_fields()["num_steps"].mean()),
    )
    run(8, "vi")
    print(
        {
            k: (round(float(v.mean()), 3), round(float(v.std()), 3))
            for k, v in vi_draws.items()
        }
    )
    lo = jnp.log
    for gc in (AutoNormal, AutoMultivariateNormal):
        gd = gc(model)
        r = SVI(model, gd, optax.adam(0.02), Trace_ELBO(num_particles=4)).run(
            jr.key(3), 1500, progress_bar=False
        )
        q = gd.sample_posterior(jr.key(4), r.params, sample_shape=(4000,))
        print(
            gc.__name__,
            "sd log",
            {k: round(float(lo(q[k]).std()), 3) for k in theta_draws},
        )
    print(
        "NUTS sd log", {k: round(float(lo(v).std()), 3) for k, v in theta_draws.items()}
    )
    print(
        "sd NUTS log", {k: round(float(lo(v).std()), 3) for k, v in theta_draws.items()}
    )
    theta_draws = {k: v[::20] for k, v in theta_draws.items()}
    run(9, "pred")
    print(pred_means.shape)
if PART == "sites":
    exec(
        open("snip/10.txt")
        .read()
        .replace(
            "    site_post.log_marginal_approx,", "    print(type(strategy).__name__,"
        )
        .replace(
            "site_post.converged",
            "float(site_post.log_marginal_approx),int(site_post.n_iter),bool(site_post.converged))",
        )
        .replace(
            "print(type(strategy).__name__, site_post.n_iter,",
            "print(type(strategy).__name__,",
        )
        .replace("float(", "float("),
        G,
    )
    with handlers.seed(rng_seed=0):
        for st_ in (
            px.QuasiNewtonInference(max_iter=500),
            px.LaplaceInference(precision_floor=1e-3),
        ):
            z = fixed_prior.condition_nongauss(bernoulli_lik, labels, strategy=st_)
            print(
                "more",
                type(st_).__name__,
                float(z.log_marginal_approx),
                int(z.n_iter),
                bool(z.converged),
            )
    run(11, "laplace nuts")
    L = laplace_nuts.get_samples()
    print(
        "laplace NUTS",
        {
            k: (round(float(v.mean()), 3), round(float(v.std()), 3))
            for k, v in L.items()
        },
        "div",
        int(laplace_nuts.get_extra_fields()["diverging"].sum()),
    )
    th = {k: v[::5] for k, v in L.items()}
    gx, gw = np.polynomial.hermite_e.hermegauss(32)
    gw = gw / gw.sum()

    def one(t):
        def b():
            with call_contexts(leaves):
                return rain_prior.condition_nongauss(
                    bernoulli_lik, labels, strategy=px.LaplaceInference()
                ).predict(rain_x)

        m, v = handlers.substitute(handlers.seed(b, 0), data=t)()
        return (jax.nn.sigmoid(m[:, None] + jnp.sqrt(v)[:, None] * gx) * gw).sum(1)

    pl = np.asarray(jax.lax.map(one, th)).mean(0)
    pj = np.load("joint.npz")["p"]
    print(
        "p laplace vs joint: rms",
        np.sqrt(((pl - pj) ** 2).mean()),
        "max",
        abs(pl - pj).max(),
    )
if PART == "joint":
    run(12, "joint def")
    t = time.time()
    joint_nuts.run(jr.key(7))
    J = joint_nuts.get_samples()
    print(
        "joint",
        time.time() - t,
        "s",
        {
            k: (round(float(v.mean()), 3), round(float(v.std()), 3))
            for k, v in J.items()
            if "." in k
        },
        "div",
        int(joint_nuts.get_extra_fields()["diverging"].sum()),
        "rhat",
        {
            k: round(float(np.max(v["r_hat"])), 3)
            for k, v in numpyro.diagnostics.summary(
                joint_nuts.get_samples(group_by_chain=True)
            ).items()
        },
        J.keys(),
    )
    pj = np.asarray(jax.nn.sigmoid(J["f"])).mean(0) if "f" in J else None
    np.savez("joint.npz", p=pj if pj is not None else 0)
if PART == "sparse":
    run(13, "svgp")
    print(
        "svgp elbo",
        -float(svgp_fit.losses[-1]),
        f3({k: v for k, v in svgp_fit.params.items() if "." in k}),
        pred_mean.shape,
    )
    run(14, "cvi")
    print("cvi elbo", float(elbo))
if PART == "gev":
    v = C.col("hottest_c")
    ok = ~np.isnan(v)
    hot_x = C.X[ok]
    z = (v[ok] - v[ok].mean()) / v[ok].std()
    hottest = jnp.asarray(z)
    hh = np.asarray(hot_x[:, 2])
    height_slope, c0 = np.polyfit(hh, z, 1)
    highest_offset = c0 + (z - height_slope * hh - c0).max()
    run(15, "gev")
    print(
        {
            k: (round(float(a.mean()), 3), round(float(a.std()), 3))
            for k, a in gev_draws.items()
        },
        "loss",
        gev_fit.losses[-1],
        "nan",
        int(jnp.isnan(gev_fit.losses).sum()),
    )
