import time, sys, numpy as np, pandas as pd, jax, jax.numpy as jnp, jax.random as jr, numpyro, numpyro.distributions as dist, equinox as eqx, pyrox_lgm as lgm

jax.config.update("jax_enable_x64", True)
G = "/home/user/w3/gs/"


def make(case, box=None, spacing=None, margin=None):
    """case: sst or wet; box=(e0,e1,n0,n1) in km."""
    if case == "sst":
        t = pd.read_csv(G + "data/sst_clearest_pass.csv.gz")
        t = t[t.quality >= 4]
        col = "sst_c"
        r0, sd0 = 200, 3.0
        h, m = 10, 150
        lik = lgm.Gaussian()
    else:
        t = pd.read_csv(G + "data/us_wet_day.csv")
        col = "wet"
        r0, sd0 = 400, 3.0
        h, m = 50, 300
        lik = lgm.Bernoulli()
    if box:
        t = t[t.east_km.between(*box[:2]) & t.north_km.between(*box[2:])]
    h = spacing or h
    m = margin if margin is not None else m
    P = t[["east_km", "north_km"]].to_numpy()
    y = t[col].to_numpy(float)
    corner = P.min(0) - m
    shape = tuple(int(v) for v in np.ceil((P.max(0) + m - corner) / h).astype(int) + 1)
    f = lgm.SPDE(
        grid=shape,
        spacing=h,
        name="field",
        prior=lgm.PCMatern(r0 / 2, 0.05, 3 * sd0, 0.05, d=2),
    )
    c = y.mean() if case == "sst" else 0.0
    M = lgm.LGM((f,), likelihood=lik)
    d = {"y": y, "field": P - corner, "offset": np.full(len(y), c)}
    return dict(
        M=M,
        d=d,
        P=P,
        y=y,
        corner=corner,
        shape=shape,
        h=h,
        centre=c,
        A=M.projector(d),
        case=case,
    )


def init(k):
    return np.concatenate(
        [
            np.ravel(k["M"].theta_spec()[n][1].inv(jnp.asarray(v, float)))
            for n, v in {
                "field.range_sigma": [300, 3.2] if k["case"] == "sst" else [470, 6.0],
                **({"lik.prec": 47.0} if k["case"] == "sst" else {}),
            }.items()
        ]
    )


def score(k):
    return eqx.filter_jit(
        jax.value_and_grad(
            lambda u: k["M"].log_posterior_theta(u, k["d"], projector=k["A"])
        )
    )
