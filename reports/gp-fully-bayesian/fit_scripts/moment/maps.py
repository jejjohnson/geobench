"""Everything the figures and tables need from fits to all stations: usage maps.py <mean|wet|heavy|gev|day>"""

import sys

T = sys.argv[1]
if T in ("wet", "heavy", "gev"):
    sys.argv = ["ng.py", T, "all"]
    from ng import *
elif T == "mean":
    sys.argv = ["gauss.py", "random", "0"]
    from gauss import *
else:
    sys.argv = ["st.py", "all"]
    from st import *
g = np.load("grid.npz")
EE, NN = np.meshgrid(g["e"], g["n"])
I = g["inside"]
Xs = scale(EE[I], NN[I], g["h"][I])
out = {}


def mix(m, v):
    return m.mean(0), np.sqrt(v.mean(0) + m.var(0)), v.mean(0), m.var(0)


if T == "mean":
    m, s = y0.mean(), y0.std()
    y = jnp.asarray((y0 - m) / s)
    big = jnp.zeros(149)
    for w in ("ml2", "fr", "nuts"):
        t = time.time()
        th = M[w](y, big)
        t = time.time() - t
        th = {a: b[::3] if w == "nuts" else b for a, b in th.items() if a in SITES}
        mu, v = map(np.asarray, jax.jit(pred)(th, y, big, Xs))
        a, sd, v1, v2 = mix(mu * s, v * s * s)
        out[w + "_mean"] = a + m
        out[w + "_sd"] = sd
        out[w + "_share"] = v2 / (v1 + v2)
        print(
            w,
            round(t, 1),
            "s",
            {
                k: (round(float(np.mean(x)), 3), round(float(np.std(x)), 3))
                for k, x in th.items()
            },
            "map",
            (a + m).min(),
            (a + m).max(),
            "sd",
            sd.min(),
            sd.max(),
            "share median/max",
            np.median(v2 / (v1 + v2)),
            (v2 / (v1 + v2)).max(),
            "noise sd C",
            np.sqrt(np.mean(th["noise_var"])) * s,
        )
        if w == "nuts":
            print(
                "diag",
                {
                    k: round(float(q["r_hat"]), 3)
                    for k, q in numpyro.diagnostics.summary(
                        mc.get_samples(group_by_chain=True)
                    ).items()
                    if k in SITES
                },
                "div",
                int(mc.get_extra_fields()["diverging"].sum()),
            )
            L_ = np.log(np.stack([np.asarray(th[k]) for k in SITES], 1))
            print("corr psi", SITES, np.round(np.corrcoef(L_.T), 2).tolist())
        if w == "fr":
            L_ = np.log(np.stack([np.asarray(th[k]) for k in SITES], 1))
            print("corr psi fr", np.round(np.corrcoef(L_.T), 2).tolist())
elif T == "day":
    good = ~BAD
    m, s = y0[good].mean(), y0[good].std()
    line = jnp.asarray(np.polyfit(np.asarray(X[:, 2])[good], (y0[good] - m) / s, 1))
    z = (y0 - m) / s
    al = np.ones(149, bool)
    y = lambda k, h: jnp.asarray(np.where(k, z, h))
    big = lambda k: jnp.asarray(np.where(k, 0, 1e8))
    v = MLJ(y(good, 0.0), big(good), line)
    sc = jnp.sqrt(v[0] / 2)

    def go(b):
        return handlers.substitute(handlers.seed(b, 0), data=th_(v))()

    for n, k in (("removed", good), ("left", al)):
        a, b = go(lambda: prior(line).condition(y(k, 0.0), v[0] + big(k)).predict(Xs))
        out[n] = np.asarray(a) * s + m
    l = px.DistLikelihood(
        lambda f, t, d: Hide(dist.StudentT(4.0, f, t["s"], validate_args=False)),
        theta={"s": sc},
    )
    q = go(lambda: prior(line).condition_nongauss(l, y(al, 0.0), strategy=S["laplace"]))
    a, b = go(
        lambda: (
            prior(line)
            .condition_nongauss(l, y(al, 0.0), strategy=S["laplace"])
            .predict(Xs)
        )
    )
    out["student"] = np.asarray(a) * s + m
    print(
        "max pull gauss",
        (out["left"] - out["removed"]).max(),
        "student",
        abs(out["student"] - out["removed"]).max(),
        "cells pulled > 2C",
        (out["left"] - out["removed"] > 2).sum(),
        "scale C",
        float(sc) * s,
        "noise sd",
        float(np.sqrt(v[0])) * s,
    )
else:
    m, s, line = std(HAVE)
    y = jnp.asarray(np.where(HAVE, (np.nan_to_num(y0) - m) / s, HID))
    w = "nuts" if T != "gev" else "fr"
    for w in ("ml2", w):
        th = run(y, line, w)

        def one(t):
            p = post(t, y, line)
            a, v = p.predict(Xs)
            e = {"scale": t["scale"], "shape": -t["slant"]} if T == "gev" else {}
            f = a[:, None] + jnp.sqrt(jnp.maximum(v, 1e-12))[:, None] * gx
            d = law(f, e)
            mean = d.probs if T == "wet" else d.mean
            q = (mean * gw).sum(1)
            q2 = (mean**2 * gw).sum(1)
            return q, q2, (f[:, 0] * 0 + (e["scale"] / t["slant"]) if T == "gev" else q)

        q, q2, lim = [
            np.asarray(a)
            for a in jax.jit(lambda th: jax.lax.map(one, th, batch_size=5))(th)
        ]
        out[w + "_mean"] = q.mean(0) * s + m
        out[w + "_sd"] = np.sqrt(np.maximum(q2.mean(0) - q.mean(0) ** 2, 0)) * s
        print(
            T,
            w,
            out[w + "_mean"].min(),
            out[w + "_mean"].max(),
            "sd",
            out[w + "_sd"].max(),
            {
                k: (round(float(np.mean(x)), 3), round(float(np.std(x)), 3))
                for k, x in th.items()
            },
        )
np.savez(f"map_{T}.npz", **out)
