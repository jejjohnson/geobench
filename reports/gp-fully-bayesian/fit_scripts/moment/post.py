"""Posterior draws of the kernel settings on all stations, by method: post.py <mean|rain|joint|heavy|gev>"""

import sys

T = sys.argv[1]
if T in ("mean", "joint"):
    sys.argv = ["run_part.py", "none"]
    W = T
    exec(open("run_part.py").read())
    T = W
    TT = dict()
    out = {}
    run_ = run

    def run(i, n):
        exec(compile(open(f"snip/{i:02d}.txt").read(), "s", "exec"), globals())

    if T == "mean":
        run(5, "ml2")
        out["ml2"] = np.array(
            [
                float(ml2_fit.params[k])
                for k in ("map_ml2.lengthscale", "map_ml2.variance", "noise_var")
            ]
        )
        out["map"] = np.array(
            [
                float(theta_map[k])
                for k in ("map.lengthscale", "map.variance", "noise_var")
            ]
        )
        K = ("map.lengthscale", "map.variance", "noise_var")
        st = lambda q: np.stack([np.asarray(q[k]) for k in K])
        for n, gc in (("mf", AutoNormal), ("fr", AutoMultivariateNormal)):
            gd = gc(model)
            r = SVI(model, gd, optax.adam(0.02), Trace_ELBO(num_particles=4)).run(
                jr.key(3), 1500, progress_bar=False
            )
            out[n] = st(gd.sample_posterior(jr.key(4), r.params, sample_shape=(4000,)))
        nuts = MCMC(NUTS(model), num_warmup=500, num_samples=4000, progress_bar=False)
        nuts.run(jr.key(2))
        out["nuts"] = st(nuts.get_samples())
    else:
        run(12, "joint")
        joint_nuts.run(jr.key(7))
        J = joint_nuts.get_samples()
        out["joint"] = np.stack(
            [np.asarray(J["map.lengthscale"]), np.asarray(J["map.variance"])]
        )
else:
    sys.argv = ["ng.py", {"rain": "wet"}.get(T, T), "all"]
    import os

    os.chdir("spain")
    sys.path.insert(0, ".")
    from ng import *

    os.chdir("..")
    m, s, line = std(HAVE)
    y = jnp.asarray(np.where(HAVE, (np.nan_to_num(y0) - m) / s, HID))
    out = {}
    for w in ("ml2", "fr") + (("nuts",) if T != "gev" else ()):
        th = run(y, line, w)
        L = [k for k in th if k.endswith("lengthscale")][0]
        V = L.replace("lengthscale", "variance")
        out[w] = np.stack([np.asarray(th[L]), np.asarray(th[V])])
for k, v in out.items():
    print(
        T,
        k,
        v.shape,
        np.round(v.mean(-1), 3) if v.ndim > 1 else np.round(v, 3),
        np.round(v.std(-1), 3) if v.ndim > 1 else "",
    )
np.savez(f"post_{T}.npz", **out)
