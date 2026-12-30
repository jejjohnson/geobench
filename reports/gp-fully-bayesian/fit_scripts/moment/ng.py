"""Rain, heavy rain and hottest reading: usage ng.py <wet|heavy|gev> <random|squares|all> <repeats>"""

from common import *
import sys, json, time
from jax.scipy.special import logsumexp
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV

T, SCH = sys.argv[1:3]
REP = [int(c) for c in sys.argv[3]] if len(sys.argv) > 3 else [0]
y0 = col(dict(wet="wet_day", heavy="heavy_rain_days", gev="hottest_c")[T])
HAVE = ~np.isnan(y0)
HID = -999.0


class Hide(dist.Distribution):
    """The same law, with log density 0 at a hidden station."""

    support = dist.constraints.real

    def __init__(s, b):
        s.b = b
        super().__init__(b.batch_shape, b.event_shape, validate_args=False)

    def log_prob(s, y):
        h = y < -900
        return jnp.where(h, 0.0, s.b.log_prob(jnp.where(h, 1.0, y)))


def law(f, th):
    return dict(
        wet=lambda: dist.Bernoulli(logits=f, validate_args=False),
        heavy=lambda: dist.Poisson(jnp.exp(f), validate_args=False),
        gev=lambda: GEV(
            loc=f, scale=th["scale"], shape=th["shape"], validate_args=False
        ),
    )[T]()


def lik(th):
    return px.DistLikelihood(lambda f, t, d: Hide(law(f, t)), theta=th)


K, L = kernel("g")
NAMES = ["gplane.variance", "gplane.bias", "gmap.variance", "gmap.lengthscale"] + (
    ["scale", "slant"] if T == "gev" else []
)
LAP = (
    px.LaplaceInference(max_iter=300, damping=0.25, tol=1e-5)
    if T == "gev"
    else px.LaplaceInference(max_iter=40)
)
h = X[:, 2]


def prior(line):
    return px.GPPrior(K, X, mean_fn=lambda x: line[0] * x[:, 2] + line[1])


def extra():
    if T != "gev":
        return {}
    return {
        "scale": numpyro.sample("scale", dist.LogNormal(-1.0, 1.0)),
        "shape": -numpyro.sample("slant", dist.Beta(2.0, 6.0)),
    }


def evidence(y, line, th):
    """pyrox's Laplace evidence; the gradient goes through one more Newton step from the converged mode,
    which gives the implicit derivative exactly and costs two factors instead of a GMRES solve."""
    p = prior(line)
    mu = line[0] * X[:, 2] + line[1]
    Kt = K(X, X) + 1e-6 * jnp.eye(len(X))
    ll = lambda f, yi: Hide(law(f, th)).log_prob(yi)
    f0 = jax.lax.stop_gradient(p.condition_nongauss(lik(th), y, strategy=LAP).q_mean)
    g = jax.vmap(jax.grad(ll))(f0, y)
    w = jnp.maximum(-jax.vmap(jax.grad(jax.grad(ll)))(f0, y), 1e-6)
    r = jnp.sqrt(w)
    C = jnp.linalg.cholesky(jnp.eye(len(X)) + r[:, None] * Kt * r[None])
    sol = lambda b: jax.scipy.linalg.cho_solve((C, True), b)
    b = w * (f0 - mu) + g
    a = b - r * sol(r * (Kt @ b))
    f = Kt @ a + mu
    g2 = jax.vmap(jax.grad(ll))(f, y)
    w2 = jnp.maximum(-jax.vmap(jax.grad(jax.grad(ll)))(f, y), 1e-6)
    r2 = jnp.sqrt(w2)
    C2 = jnp.linalg.cholesky(jnp.eye(len(X)) + r2[:, None] * Kt * r2[None])
    return jax.vmap(ll)(f, y).sum() - 0.5 * a @ (f - mu) - jnp.log(jnp.diag(C2)).sum()


def model(y, line):
    th = extra()
    with call_contexts(L):
        numpyro.factor("y", evidence(y, line, th))


INIT = jnp.array([0.5, 0.5, 0.5, 2.5] + ([0.6, 0.1] if T == "gev" else []))


def sites(psi):
    d = dict(zip(NAMES, jnp.exp(psi)))
    if T == "gev":
        d["slant"] = jax.nn.sigmoid(psi[5])
    return d


INV = (
    jnp.log(INIT).at[5].set(jax.scipy.special.logit(0.1))
    if T == "gev"
    else jnp.log(INIT)
)


def post(th, y, line):
    def b():
        e = extra()
        with call_contexts(L):
            return prior(line).condition_nongauss(lik(e), y, strategy=LAP)

    return handlers.substitute(handlers.seed(b, 0), data=th)()


def ml2(y, line):
    def f(q):
        def b():
            e = extra()
            with call_contexts(L):
                return evidence(y, line, e)

        lp = handlers.substitute(handlers.seed(b, 0), data=sites(q))()
        if T == "gev":
            lp = lp + sum(
                d.log_prob(v)
                for d, v in zip(
                    [dist.LogNormal(0.0, 1.0)] * 4
                    + [dist.LogNormal(-1.0, 1.0), dist.Beta(2.0, 6.0)],
                    sites(q).values(),
                )
            )
        return -lp

    o = optax.adam(0.03)

    def st(c, _):
        p, s = c
        g = jax.grad(f)(p)
        ok = jnp.all(jnp.isfinite(g))
        g = jnp.where(ok, g, 0.0)
        u, s = o.update(g, s)
        return (optax.apply_updates(p, u), s), ok

    (p, _), ok = jax.lax.scan(st, (INV, o.init(INV)), None, length=500)
    return {k: v[None] for k, v in sites(p).items()}


G = AutoMultivariateNormal(
    model,
    init_loc_fn=numpyro.infer.init_to_value(values=dict(zip(NAMES, INIT))),
    init_scale=0.1,
)


def vi(y, line):
    r = SVI(
        model,
        G,
        optax.apply_if_finite(
            optax.adam(optax.exponential_decay(0.03, 700, 0.1)), 1000
        ),
        Trace_ELBO(num_particles=2),
    ).run(jr.key(2), 1000, y, line, progress_bar=False)
    return G.sample_posterior(jr.key(3), r.params, sample_shape=(150,))


mc = MCMC(
    NUTS(
        model, init_strategy=numpyro.infer.init_to_value(values=dict(zip(NAMES, INIT)))
    ),
    num_warmup=300,
    num_samples=500,
    progress_bar=False,
)
gx, gw = np.polynomial.hermite_e.hermegauss(32)
gx = jnp.asarray(gx)
gw = jnp.asarray(gw / gw.sum())


def pred(th, y, line):
    """per draw: mean of the law, E[p(y0)], latent mean and variance, convergence"""

    def one(t):
        p = post(t, y, line)
        m, v = p.predict(X)
        f = m[:, None] + jnp.sqrt(jnp.maximum(v, 1e-12))[:, None] * gx
        e = {"scale": t["scale"], "shape": -t["slant"]} if T == "gev" else {}
        d = law(f, e)
        mean = d.probs if T == "wet" else d.mean
        lp = jax.scipy.special.logsumexp(
            d.log_prob(jnp.where(jnp.isnan(yy), 1.0, yy)[:, None]), b=gw, axis=1
        )
        return (
            (mean * gw).sum(1),
            lp,
            m,
            v,
            p.converged,
            p.log_marginal_approx,
            p.n_iter,
        )

    return jax.lax.map(one, th, batch_size=10)


yy = None


def std(seen):
    if T != "gev":
        return 0.0, 1.0, jnp.zeros(2)
    m, s = y0[seen].mean(), y0[seen].std()
    c = np.polyfit(np.asarray(h)[seen], (y0[seen] - m) / s, 1)
    c[1] += ((y0[seen] - m) / s - np.polyval(c, np.asarray(h)[seen])).max()
    return m, s, jnp.asarray(c)


P = None


def run(y, line, which):
    if which == "nuts":
        mc.run(jr.key(1), y, line)
        d = mc.get_samples()
        return {k: v[::3] for k, v in d.items() if k in NAMES}
    d = FIT[which](y, line)
    return {k: v for k, v in d.items() if k in NAMES}


FIT = {"ml2": jax.jit(ml2), "fr": jax.jit(vi)}


def _pred(th, y, line, full):
    global yy
    yy = full
    return pred(th, y, line)


PR = jax.jit(_pred)


def summarise(th, y, line, m, s):
    full = jnp.asarray((y0 - m) / s)
    mean, lp, fm, fv, c, ev, n = [np.asarray(a) for a in PR(th, y, line, full)]
    return (
        mean.mean(0) * s + m,
        logsumexp(lp, axis=0) - np.log(len(lp)) - np.log(s),
        fm,
        fv,
        c,
        ev,
        n,
    )


WHICH = sys.argv[4].split(",") if len(sys.argv) > 4 else ["ml2", "fr", "nuts"]
if __name__ == "__main__":
    if SCH == "all":
        m, s, line = std(HAVE)
        y = jnp.asarray(np.where(HAVE, (np.nan_to_num(y0) - m) / s, HID))
        for w in WHICH:
            t = time.time()
            th = run(y, line, w)
            r = summarise(th, y, line, m, s)
            print(
                w,
                round(time.time() - t, 1),
                "s",
                {
                    k: (round(float(np.mean(v)), 3), round(float(np.std(v)), 3))
                    for k, v in th.items()
                },
                "conv",
                r[4].mean(),
                "ev",
                r[5][:3],
                "it",
                r[6].mean(),
                flush=True,
            )
            if w == "nuts":
                print(
                    {
                        k: round(float(v["r_hat"]), 3)
                        for k, v in numpyro.diagnostics.summary(
                            mc.get_samples(group_by_chain=True)
                        ).items()
                        if k in NAMES
                    },
                    "div",
                    int(mc.get_extra_fields()["diverging"].sum()),
                )
        sys.exit()
    F = folds(SCH)
    acc = {}
    for r in REP:
        q = {k: np.full((3, 149), np.nan) for k in ["nn"] + WHICH}
        t = time.time()
        for f in range(5):
            hid = (F[r] == f) & HAVE
            seen = HAVE & (F[r] != f)
            m, s, line = std(seen)
            y = jnp.asarray(np.where(seen, (np.nan_to_num(y0) - m) / s, HID))
            q["nn"][0][hid] = neighbours(
                np.nan_to_num(y0), seen, line=T != "wet" and T != "heavy"
            )[hid]
            for w in WHICH:
                th = run(y, line, w)
                a = summarise(th, y, line, m, s)
                q[w][0][hid] = a[0][hid]
                q[w][1][hid] = a[1][hid]
                q[w][2][hid] = a[4].mean()
        np.savez(f"{T}_{SCH}_{r}.npz", fold=F[r], **q)
        for w, c in q.items():
            acc.setdefault(w, []).append(
                [float(np.sqrt(np.nanmean((c[0] - y0) ** 2)))]
                + (
                    []
                    if w == "nn"
                    else [float(-np.nanmean(c[1])), float(np.nanmean(c[2]))]
                )
            )
        print(
            T,
            SCH,
            r,
            round(time.time() - t),
            "s",
            {k: np.round(v[-1], 3).tolist() for k, v in acc.items()},
            flush=True,
        )
    json.dump(acc, open(f"{T}_{SCH}_{sys.argv[3]}.json", "w"))
