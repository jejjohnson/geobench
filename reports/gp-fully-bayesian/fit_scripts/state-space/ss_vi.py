from common import *
import time, optax, numpyro, numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal
from pyrox_ssm import (
    MarkovGPPrior,
    MaternSDE,
    PeriodicSDE,
    QuasiPeriodicSDE,
    SumSDE,
    markov_gp_factor,
)

t, y, ts, yte, m, s = co2()
print("N", t.shape, "sd", s)
INIT = {
    "trend_var": 25.0,
    "trend_ell": 60.0,
    "seas_var": 0.03,
    "seas_ell": 90.0,
    "per_ell": 1.3,
    "period": 1.0,
    "med_var": 3e-3,
    "med_ell": 1.2,
    "short_var": 2e-4,
    "short_ell": 0.13,
    "noise_var": 2e-4,
}


def sde(th):
    trend = MaternSDE(
        th["trend_var"], th["trend_ell"], order=2
    )  # Matérn-5/2 ≈ SE trend
    seas = QuasiPeriodicSDE(
        MaternSDE(th["seas_var"], th["seas_ell"], order=0),
        PeriodicSDE(jnp.asarray(1.0), th["per_ell"], th["period"], n_harmonics=6),
    )
    med = MaternSDE(th["med_var"], th["med_ell"], order=1)  # Matérn-3/2 ≈ RQ
    short = MaternSDE(th["short_var"], th["short_ell"], order=0)
    return SumSDE((trend, seas, med, short))


print("state dim", sde({k: jnp.asarray(v) for k, v in INIT.items()}).state_dim)


def model_bayes():
    th = {
        k: numpyro.sample(k, dist.LogNormal(jnp.log(v), 3.0)) for k, v in INIT.items()
    }
    markov_gp_factor("y", MarkovGPPrior(sde(th), t), y, th["noise_var"])


def model_ml2():
    th = {
        k: numpyro.param(k, jnp.asarray(v), constraint=dist.constraints.positive)
        for k, v in INIT.items()
    }
    markov_gp_factor("y", MarkovGPPrior(sde(th), t), y, th["noise_var"])


t0 = time.time()
res = SVI(model_ml2, lambda: None, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(0), 2000, progress_bar=False
)
th = res.params
print("ML2 time", time.time() - t0, "final -logp", res.losses[-1])
print({k: float(v) for k, v in th.items()})
cond = MarkovGPPrior(sde(th), t).condition(y, th["noise_var"])
mu, v = cond.predict(ts)
print("ML2 rmse,nlpd", rmse_nlpd(mu, v + th["noise_var"], yte, m, s))
import numpy as np


def pred(thd):
    c = MarkovGPPrior(sde(thd), t).condition(y, thd["noise_var"])
    mu, v = c.predict(ts)
    return mu, v + thd["noise_var"]


for G in (AutoNormal, AutoMultivariateNormal):
    t0 = time.time()
    g = G(model_bayes, init_loc_fn=init_to_value(values=th))
    r = SVI(model_bayes, g, optax.adam(0.01), Trace_ELBO()).run(
        jr.key(2), 2000, progress_bar=False
    )
    P = g.sample_posterior(jr.key(3), r.params, sample_shape=(50,))
    jax.block_until_ready(P)
    print(G.__name__, "svi time", time.time() - t0, flush=True)
    P = {k: np.asarray(v) for k, v in P.items()}
    for k in ("trend_ell", "period", "noise_var"):
        print(" ", k, np.median(P[k]), np.percentile(P[k], [5, 95]))
    mus, vs = jax.lax.map(pred, {k: jnp.asarray(v) for k, v in P.items()})
    print(G.__name__, "rmse,nlpd", rmse_nlpd(mus, vs, yte, m, s), flush=True)
