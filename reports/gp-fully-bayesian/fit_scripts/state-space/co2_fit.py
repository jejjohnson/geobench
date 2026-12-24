import sys

sys.path.insert(0, "/home/user/w3/src")
exec(open("/home/user/w3/src/ss_vi.py").read().split("import numpy as np\ndef pred")[0])
import numpy as np, json


def pred(thd):
    c = MarkovGPPrior(sde(thd), t).condition(y, thd["noise_var"])
    mu, v = c.predict(ts)
    return mu, v + thd["noise_var"]


def summ(mus, vs):
    mus = np.atleast_2d(np.asarray(mus)) * s + m
    vs = np.atleast_2d(np.asarray(vs)) * s**2
    mean = mus.mean(0)
    sd = np.sqrt(vs.mean(0) + mus.var(0))
    cov = float(np.mean(np.abs(yte - mean) < 1.96 * sd))
    return mean, sd, cov


out = {}
which = sys.argv[1]
if which == "ml2":
    mu, v = pred(th)
    mean, sd, cov = summ(mu, v)
    P = {k: np.asarray(a)[None] for k, a in th.items()}
    print("cov", cov)
    # parts of the signal on the training months
    # split: smoothed trend / seasonal alone via kernels at theta-hat
    tt = np.concatenate([np.asarray(t), np.asarray(ts)])
else:
    G = dict(mf=AutoNormal, fr=AutoMultivariateNormal)[which]
    t0 = time.time()
    g = G(model_bayes, init_loc_fn=init_to_value(values=th))
    r = SVI(model_bayes, g, optax.adam(0.01), Trace_ELBO()).run(
        jr.key(2), 2000, progress_bar=False
    )
    print("svi", time.time() - t0, flush=True)
    P = g.sample_posterior(jr.key(3), r.params, sample_shape=(4000,))
    P = {k: np.asarray(a) for k, a in P.items()}
    P50 = g.sample_posterior(jr.key(3), r.params, sample_shape=(50,))
    mus, vs = jax.lax.map(pred, P50)
    print(rmse_nlpd(mus, vs, yte, m, s))
    mean, sd, cov = summ(mus, vs)
    print("cov", cov)
for k, a in P.items():
    print(k, np.percentile(a, [5, 50, 95]))
np.savez(
    f"/home/user/w3/ss/{which}.npz",
    mean=mean,
    sd=sd,
    cov=cov,
    **{"th_" + k: a for k, a in P.items()},
)
