# The running example solved in moment form: ML-II, then mean-field and full-rank VI. No NUTS.
import sys, json, time

sys.path.insert(0, "/mnt/project-files/fully-bayesian-gp")
import fbgp as F, numpy as np, jax, jax.numpy as jnp
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal

Xtr, ytr, Xte, yte = F.load("co2")
ym, ys = ytr.mean(), ytr.std()
X = jnp.asarray(Xtr)
Xs = jnp.asarray(Xte)
y = jnp.asarray((ytr - ym) / ys)
yt = jnp.asarray(yte)
I = F.default_inits("co2", 1)
out = {}


def save(tag, k, l, th, t0):
    m, v = F.predictive("co2", X, y, Xs, k, l, th)
    r, (p, lo, hi) = F.metrics(m, v, yt, ys, ym)
    m = np.asarray(m) * ys + ym
    v = np.asarray(v) * ys**2
    out[tag] = dict(
        r,
        sec=time.time() - t0,
        mean=np.asarray(p).tolist(),
        lo=np.asarray(lo).tolist(),
        hi=np.asarray(hi).tolist(),
        within=v.mean(0).tolist(),
        between=m.var(0).tolist(),
        theta={
            a: np.percentile(np.asarray(b), [5, 50, 95]).tolist() for a, b in th.items()
        },
    )
    print(
        tag,
        r,
        "end",
        p[-1],
        lo[-1],
        hi[-1],
        "obs",
        yte[-1],
        "sd within/between end",
        v.mean(0)[-1] ** 0.5,
        m.var(0)[-1] ** 0.5,
        {a: np.round(b, 4).tolist() for a, b in out[tag]["theta"].items()},
        round(time.time() - t0),
        "s",
        flush=True,
    )
    json.dump(out, open("co2_solved.json", "w"))


t0 = time.time()
M, k, l = F.make_model("co2", X, y, I, False)
th, loss = F.fit_ml2(M, 3000, 0.01)
print("loss", loss[0], loss[-1])
save("ml2", k, l, {a: b[None] for a, b in th.items()}, t0)
M, k, l = F.make_model("co2", X, y, I, True)
iv = {a: jnp.asarray(b) for a, b in I.items()}
for tag, G in (("fr", AutoMultivariateNormal), ("mf", AutoNormal)):
    t0 = time.time()
    d, loss = F.fit_vi(M, G, iv, 3000, 0.02, 4)
    print(tag, "loss", loss[0], loss[-300:].mean(), np.isfinite(loss).all(), flush=True)
    idx = np.linspace(0, 999, 200).astype(int)
    save(tag, k, l, {a: b[idx] for a, b in d.items() if a in I}, t0)
