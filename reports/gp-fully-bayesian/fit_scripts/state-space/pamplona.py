import sys, time, json, numpy as np, jax, jax.numpy as jnp, jax.random as jr, optax, csv, numpyro, numpyro.distributions as dist

jax.config.update("jax_enable_x64", True)
import pyrox_gp as px, gaussx_infer
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoNormal
from pyrox_ssm import *

R = list(csv.DictReader(open("/home/user/w3/gh/pamplona.csv")))
day = jnp.arange(365.0)
high = np.array([float(r["high_c"]) for r in R])
bad = np.array([int(r["bad"]) for r in R])
mm = np.array([float(r["rain_mm"]) for r in R])
hm, hs = high.mean(), high.std()
highs = jnp.asarray((high - hm) / hs)
rained = jnp.asarray((mm >= 1).astype(float))
bern = px.BernoulliLikelihood()
q = lambda a: np.percentile(np.asarray(a), [5, 50, 95]).round(3).tolist()
W = sys.argv[1]


def th(rate=1.0):
    v = numpyro.sample("variance", dist.LogNormal(0.0, 1.0))
    l = numpyro.sample("lengthscale", dist.LogNormal(jnp.log(10.0), 1.0))
    return v, l


def map_(m, iv, n=400):
    g = __import__("numpyro.infer.autoguide", fromlist=["AutoDelta"]).AutoDelta(
        m, init_loc_fn=init_to_value(values=iv)
    )
    t0 = time.time()
    r = SVI(m, g, optax.adam(0.05), Trace_ELBO()).run(jr.key(0), n, progress_bar=False)
    p = {k: float(v) for k, v in g.median(r.params).items()}
    print("MAP", p, float(r.losses[-1]), round(time.time() - t0, 1), flush=True)
    return p


if W == "high":

    def m():
        v, l = th()
        s = numpyro.sample("scale", dist.LogNormal(-1.0, 1.0))
        markov_laplace_factor(
            "y",
            MarkovGPPrior(MaternSDE(v, l, order=1), day),
            px.DistLikelihood(
                lambda f, t, d: dist.StudentT(4.0, f, t["s"]), theta={"s": s}
            ),
            highs,
            strategy=LaplaceMarkovInference(),
        )

    def g():
        v, l = th()
        s = numpyro.sample("scale", dist.LogNormal(-1.0, 1.0))
        markov_gp_factor("y", MarkovGPPrior(MaternSDE(v, l, order=1), day), highs, s**2)

    iv = dict(variance=1.0, lengthscale=20.0, scale=0.3)
    a = map_(g, iv)
    try:
        b = map_(m, iv)
    except Exception as e:
        print("t fail", repr(e)[:500])
        b = a
    P = MarkovGPPrior(MaternSDE(b["variance"], b["lengthscale"], order=1), day)
    lik = px.StudentTLikelihood(df=4.0, scale=b["scale"])
    out = {}
if W == "rain":

    def m():
        v, l = th()
        markov_laplace_factor(
            "y",
            MarkovGPPrior(MaternSDE(v, l, order=1), day),
            bern,
            rained,
            strategy=LaplaceMarkovInference(),
        )

    b = map_(m, dict(variance=1.0, lengthscale=8.0))
    P = MarkovGPPrior(MaternSDE(b["variance"], b["lengthscale"], order=1), day)
    lik = bern
    out = {}
if W in ("high", "rain"):
    yy = highs if W == "high" else rained
    for S in (
        LaplaceMarkovInference,
        GaussNewtonMarkovInference,
        PosteriorLinearizationMarkov,
        ExpectationPropagationMarkov,
    ):
        kw = {}
        c = P.condition_nongauss(lik, yy, strategy=S(**kw))
        print(
            S.__name__,
            "logZ",
            round(float(c.log_marginal_approx), 3),
            bool(c.converged),
            int(c.n_iter),
            flush=True,
        )
        out[S.__name__] = np.asarray(c.q_mean)
        out[S.__name__ + "_v"] = np.asarray(c.q_var)
    if W == "high":
        c = MarkovGPPrior(
            MaternSDE(a["variance"], a["lengthscale"], order=1), day
        ).condition(highs, jnp.asarray(a["scale"] ** 2))
        mu, v = c.predict(day)
        out["gauss"] = np.asarray(mu)
        out["gauss_v"] = np.asarray(v)
    np.savez(f"p_{W}.npz", **out, **{"map_" + k: v for k, v in b.items()})
if W == "nuts":

    def m():
        v, l = th()
        markov_laplace_factor(
            "y",
            MarkovGPPrior(MaternSDE(v, l, order=1), day),
            bern,
            rained,
            strategy=LaplaceMarkovInference(),
        )

    t0 = time.time()
    mc = MCMC(
        NUTS(m, max_tree_depth=6), num_warmup=300, num_samples=300, progress_bar=False
    )
    mc.run(jr.key(1), extra_fields=("num_steps", "diverging"))
    S = mc.get_samples()
    e = mc.get_extra_fields()
    print(
        "nuts lap",
        {k: q(v) for k, v in S.items()},
        int(e["diverging"].sum()),
        float(e["num_steps"].mean()),
        round(time.time() - t0),
    )
    np.savez("p_nuts.npz", **S)
if W == "joint":

    def m():
        v, l = th()
        f = markov_gp_innovations_sample(
            "f", MarkovGPPrior(MaternSDE(v, l, order=1), day)
        )
        numpyro.deterministic("fx", f)
        numpyro.sample("obs", dist.Bernoulli(logits=f), obs=rained)

    t0 = time.time()
    mc = MCMC(NUTS(m), num_warmup=300, num_samples=600, progress_bar=False)
    mc.run(jr.key(2), extra_fields=("num_steps", "diverging"))
    S = mc.get_samples()
    e = mc.get_extra_fields()
    print(
        "joint",
        list(S),
        {k: q(S[k]) for k in ("variance", "lengthscale")},
        int(e["diverging"].sum()),
        float(e["num_steps"].mean()),
        round(time.time() - t0),
    )
    np.savez(
        "p_joint.npz",
        variance=S["variance"],
        lengthscale=S["lengthscale"],
        p=np.asarray(jax.nn.sigmoid(S["fx"])).mean(0),
        lo=np.percentile(np.asarray(jax.nn.sigmoid(S["fx"])), 5, axis=0),
        hi=np.percentile(np.asarray(jax.nn.sigmoid(S["fx"])), 95, axis=0),
    )
    print(
        {
            k: round(float(v["n_eff"]), 0)
            for k, v in numpyro.diagnostics.summary(
                {k: S[k][None] for k in ("variance", "lengthscale")}
            ).items()
        }
    )
if W == "sparse":
    Z = jnp.linspace(0.0, 364.0, 60)

    def model():
        v = numpyro.param("variance", 1.0, constraint=dist.constraints.positive)
        l = numpyro.param("lengthscale", 8.0, constraint=dist.constraints.positive)
        mu = numpyro.param("u_mean", jnp.zeros(60))
        L = numpyro.param(
            "u_tril", 0.1 * jnp.eye(60), constraint=dist.constraints.lower_cholesky
        )
        sparse_markov_factor(
            "elbo",
            SparseMarkovGPPrior(MaternSDE(v, l, order=1), Z),
            px.WhitenedGuide(mu, L),
            bern,
            day,
            rained,
            integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
        )

    t0 = time.time()
    r = SVI(model, lambda: None, optax.adam(0.02), Trace_ELBO()).run(
        jr.key(0), 2000, progress_bar=False
    )
    print(
        "sparse",
        -float(r.losses[-1]),
        {k: float(r.params[k]) for k in ("variance", "lengthscale")},
        round(time.time() - t0, 1),
    )
