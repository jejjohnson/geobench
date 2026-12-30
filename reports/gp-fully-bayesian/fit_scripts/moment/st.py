"""One day's highs with a bad sensor: Student-t against Gaussian. usage st.py <all|cv>"""

from common import *
import sys, json, time

y0 = col("one_day_high_c")
BAD = np.array([r["station"] == "SPE00156270" for r in rows])
assert BAD.sum() == 1
print(
    "faulty flags",
    [r["faulty"] for r in rows if r["faulty"] not in ("0", "", "False")][:3],
)
near = (DKM[BAD][0] < 50) & ~BAD
print("stations within 50 km", near.sum(), "height", H[BAD], "value", y0[BAD])


class Hide(dist.Distribution):
    support = dist.constraints.real

    def __init__(s, b):
        s.b = b
        super().__init__(b.batch_shape, b.event_shape, validate_args=False)

    def log_prob(s, y):
        h = y < -900
        return jnp.where(h, 0.0, s.b.log_prob(jnp.where(h, 1.0, y)))


K, L = kernel("g")
SITES = [
    "noise_var",
    "gplane.variance",
    "gplane.bias",
    "gmap.variance",
    "gmap.lengthscale",
]


def prior(line):
    return px.GPPrior(K, X, mean_fn=lambda x: line[0] * x[:, 2] + line[1])


# the kernel: ML-II on the day with the fault removed, then held fixed for every row (as in the report)
def ml(y, big, line):
    def f(p):
        th = dict(zip(SITES, jnp.exp(p)))
        return -handlers.substitute(
            handlers.seed(
                lambda: prior(line).log_marginal(y, th["noise_var"] + big), 0
            ),
            data=th,
        )()

    o = optax.adam(0.03)
    p = jnp.log(jnp.array([0.05, 0.5, 0.5, 0.5, 2.5]))

    def st(c, _):
        p, s = c
        u, s = o.update(jax.grad(f)(p), s)
        return (optax.apply_updates(p, u), s), None

    return jnp.exp(jax.lax.scan(st, (p, o.init(p)), None, length=1200)[0][0])


def th_(v):
    return {k: a for k, a in zip(SITES, v)}


def gauss(v, y, big, line):
    return handlers.substitute(
        handlers.seed(lambda: prior(line).condition(y, v[0] + big).predict(X), 0),
        data=th_(v),
    )()


S = dict(
    ep=px.ExpectationPropagation(max_iter=300),
    ep2=px.ExpectationPropagation(max_iter=1000, damping=0.1),
    pl=px.PosteriorLinearization(max_iter=300),
    pl2=px.PosteriorLinearization(max_iter=1000, damping=0.1),
    laplace=px.LaplaceInference(damping=0.5, max_iter=300),
    gn=px.GaussNewtonInference(damping=0.5, max_iter=300),
)


def stud(k):
    def f(v, y, line, scale):
        lik = (
            px.DistLikelihood(
                lambda f: Hide(dist.StudentT(4.0, f, scale, validate_args=False))
            )
            if 0
            else px.DistLikelihood(
                lambda f, t, d: Hide(
                    dist.StudentT(4.0, f, t["s"], validate_args=False)
                ),
                theta={"s": scale},
            )
        )

        def b():
            q = prior(line).condition_nongauss(lik, y, strategy=S[k])
            return q.predict(X) + (q.converged, q.n_iter)

        return handlers.substitute(handlers.seed(b, 0), data=th_(v))()

    return jax.jit(f)


ST = {k: stud(k) for k in S}
MLJ = jax.jit(ml)
GA = jax.jit(gauss)


def fit(seen):
    """seen: stations we may use, the bad one included when it is not hidden"""
    good = seen & ~BAD
    m, s = y0[good].mean(), y0[good].std()
    line = jnp.asarray(np.polyfit(np.asarray(X[:, 2])[good], (y0[good] - m) / s, 1))
    z = (y0 - m) / s
    big = lambda k: jnp.asarray(np.where(k, 0, 1e8))
    y = lambda k, h: jnp.asarray(np.where(k, z, h))
    v = MLJ(y(good, 0.0), big(good), line)
    sc = jnp.sqrt(v[0] / 2)  # Student-t with 4 degrees of freedom has variance 2 s²
    out = {
        "removed": GA(v, y(good, 0.0), big(good), line),
        "left in": GA(v, y(seen, 0.0), big(seen), line),
    }
    info = {}
    for k in S:
        a, b, c, n = ST[k](v, y(seen, -999.0), line, sc)
        out[k] = (a, b)
        info[k] = (bool(c), int(n))
    return (
        {
            k: (np.asarray(a) * s + m, np.sqrt(np.asarray(b)) * s)
            for k, (a, b) in out.items()
        },
        info,
        np.asarray(v),
        s,
    )


if __name__ == "__main__":
    out, info, v, s = fit(np.ones(149, bool))
    print(
        "all",
        info,
        dict(zip(SITES, np.round(v, 3))),
        "noise sd",
        np.sqrt(v[0]) * s,
        "y sd",
        s,
    )
    print(
        "bad station: line says",
        {k: round(float(a[0][BAD][0]), 1) for k, a in out.items()},
    )
    print(
        "max pull",
        float((out["left in"][0] - out["removed"][0]).max()),
        float((out["ep"][0] - out["removed"][0]).max()),
    )
    np.savez("st_all.npz", **{k: np.stack(a) for k, a in out.items()}, v=v)
    for sch in ("random", "squares"):
        F = folds(sch)
        A = {}
        conv = {}
        for r in range(4):
            q = {k: np.zeros(149) for k in out}
            for f in range(5):
                hid = (F[r] == f) & ~BAD
                o, i, _, _ = fit(
                    ~hid
                )  # the bad sensor is never hidden: it is always left in
                for k in out:
                    q[k][hid] = o[k][0][hid]
                for k, (c, n) in i.items():
                    conv.setdefault(k, []).append((c, n))
            for k in out:
                A.setdefault(k, []).append(
                    [
                        np.sqrt(((q[k] - y0)[~BAD] ** 2).mean()),
                        np.sqrt(((q[k] - y0)[near] ** 2).mean()),
                    ]
                )
        print(
            sch,
            {k: np.round(np.mean(a, 0), 2).tolist() for k, a in A.items()},
            {
                k: (sum(c for c, _ in a), len(a), float(np.median([n for _, n in a])))
                for k, a in conv.items()
            },
            flush=True,
        )
        json.dump(
            {k: np.mean(a, 0).tolist() for k, a in A.items()},
            open(f"st_{sch}.json", "w"),
        )
