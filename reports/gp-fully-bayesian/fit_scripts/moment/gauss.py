from common import *
import sys, json, time
from jax.scipy.special import logsumexp

y0 = col("mean_high_c")
K, L = kernel("g")
K2, L2 = kernel("m", bayes=False)
names = {
    "gplane.variance": "mplane.variance",
    "gplane.bias": "mplane.bias",
    "gmap.variance": "mmap.variance",
    "gmap.lengthscale": "mmap.lengthscale",
}


def model(y, big):
    s = numpyro.sample("noise_var", dist.LogNormal(-2.0, 1.0))
    with call_contexts(L):
        px.gp_factor("y", px.GPPrior(K, X), y, s + big)


def score(psi, y, big):  # log p(y | exp psi), for ML-II
    th = dict(zip(SITES, jnp.exp(psi)))
    return handlers.substitute(
        handlers.seed(
            lambda: px.GPPrior(K, X).log_marginal(y, th["noise_var"] + big), 0
        ),
        data=th,
    )()


SITES = [
    "noise_var",
    "gplane.variance",
    "gplane.bias",
    "gmap.variance",
    "gmap.lengthscale",
]


def ml2(y, big):
    o = optax.adam(0.03)
    p = jnp.log(jnp.array([0.03, 0.5, 0.5, 0.5, 2.5]))
    s = o.init(p)

    def st(c, _):
        p, s = c
        g = jax.grad(lambda q: -score(q, y, big))(p)
        u, s = o.update(g, s)
        return (optax.apply_updates(p, u), s), None

    p = jax.lax.scan(st, (p, s), None, length=1200)[0][0]
    return {k: jnp.exp(p)[i][None] for i, k in enumerate(SITES)}


def vi(G):
    def f(y, big):
        g = G(model)
        r = SVI(
            model,
            g,
            optax.adam(optax.exponential_decay(0.03, 1500, 0.1)),
            Trace_ELBO(num_particles=2),
        ).run(jr.key(2), 1500, y, big, progress_bar=False)
        return g.sample_posterior(jr.key(3), r.params, sample_shape=(200,))

    return f


def pred(th, y, big, Xs=None):
    def one(t):
        def b():
            with call_contexts(L):
                return (
                    px.GPPrior(K, X)
                    .condition(y, t["noise_var"] + big)
                    .predict(X if Xs is None else Xs)
                )

        return handlers.substitute(handlers.seed(b, 0), data=t)()

    return jax.lax.map(one, th, batch_size=25)


mc = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)


def nuts(y, big):
    mc.run(jr.key(1), y, big)
    return {k: v for k, v in mc.get_samples().items()}


M = {"ml2": jax.jit(ml2), "fr": jax.jit(vi(AutoMultivariateNormal)), "nuts": nuts}
P = jax.jit(pred)
if __name__ == "__main__":
    out = {}
    for sch in sys.argv[1:2]:
        F = folds(sch)
        acc = {}
        for r in map(int, sys.argv[2]):
            q = {}
            for f in range(5):
                hid = F[r] == f
                m, s = y0[~hid].mean(), y0[~hid].std()
                y = jnp.asarray(np.where(hid, 0, (y0 - m) / s))
                big = jnp.asarray(np.where(hid, 1e8, 0.0))
                q.setdefault("nn", np.zeros(149))[hid] = neighbours(y0, ~hid)[hid]
                for k, fit in M.items():
                    th = fit(y, big)
                    th = {
                        a: b[::3] if k == "nuts" else b
                        for a, b in th.items()
                        if a in SITES
                    }
                    mu, v = P(th, y, big)
                    mu = np.asarray(mu) * s + m
                    v = (np.asarray(v) + np.asarray(th["noise_var"])[:, None]) * s * s
                    c = q.setdefault(k, np.zeros((3, 149)))
                    lp = logsumexp(
                        dist.Normal(mu, np.sqrt(v)).log_prob(y0), axis=0
                    ) - np.log(len(mu))
                    u = np.asarray(
                        jax.scipy.stats.norm.cdf((y0 - mu) / np.sqrt(v))
                    ).mean(0)
                    c[0][hid] = mu.mean(0)[hid]
                    c[1][hid] = np.asarray(lp)[hid]
                    c[2][hid] = ((u > 0.025) & (u < 0.975))[hid]
            np.savez(
                f"g_{sch}_{r}.npz",
                **{k: np.asarray(c) for k, c in q.items()},
                fold=F[r],
            )
            for k, c in q.items():
                acc.setdefault(k, []).append(
                    [
                        float(np.sqrt(((c if k == "nn" else c[0]) - y0) ** 2).mean())
                        if 0
                        else float(
                            np.sqrt((((c if k == "nn" else c[0]) - y0) ** 2).mean())
                        )
                    ]
                    + ([] if k == "nn" else [float(-c[1].mean()), float(c[2].mean())])
                )
            print(
                sch,
                r,
                {k: np.round(v[-1], 3).tolist() for k, v in acc.items()},
                flush=True,
            )
        out[sch] = acc
        print(
            sch,
            "MEAN",
            {k: np.round(np.mean(v, 0), 3).tolist() for k, v in acc.items()},
            flush=True,
        )
    json.dump(out, open(f"gauss_cv_{sys.argv[1]}_{sys.argv[2]}.json", "w"))
