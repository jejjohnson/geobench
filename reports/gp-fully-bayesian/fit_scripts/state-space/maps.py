from base import *

T = rd("transport")
H0 = th0("transport")
t = jnp.asarray(T.t.values, float)
y = T.y.values
na = np.isnan(y)
mk = jnp.asarray(~na)
yy = jnp.asarray(np.nan_to_num(y))


def smooth(h):
    c = MarkovGPPrior(tsde(h), t, mean_fn=lambda s: 0.0 * s + h["level"]).condition(
        yy, h["noise"] ** 2, mask=mk
    )
    z = c.smoothed_means
    V = c.smoothed_covs
    H = jnp.array([1.0, 0, 1, 1, 0, 1, 0, 1, 0])
    f = z @ H
    W = jnp.array([0.0, 0, 0, 1, 0, 1, 0, 1, 0])
    return dict(
        f=f + h["level"],
        v=jnp.einsum("a,nab,b->n", H, V, H),
        quick=z[:, 0],
        slow=z[:, 2],
        wave=z @ W + h["level"],
    )


S = jax.jit(smooth)
b = {k: np.asarray(v) for k, v in S({k: jnp.asarray(v) for k, v in H0.items()}).items()}
r = y - b["f"]
print("resid sd", np.nanstd(r))
print({k: (b[k].std(), b[k].min(), b[k].max()) for k in ("quick", "slow", "wave")})
P = np.load("g_fullfr_fr.npz")
D = dict(best={k: v.astype(np.float32) for k, v in b.items()})
n = 50
s0 = time.time()
L = []
for i in range(n):
    L.append(
        {
            k: np.asarray(v)
            for k, v in S({k: jnp.asarray(P[k][i]) for k in P.files}).items()
        }
    )
print("50 smooths", time.time() - s0)
f = np.stack([a["f"] for a in L])
v = np.stack([a["v"] for a in L])
m = f.mean(0)
sd = np.sqrt(v.mean(0) + f.var(0))
w = np.stack([a["wave"] for a in L])
d = m - b["f"]
g = (T.date >= "1998-10-23") & (T.date <= "2000-06-18")
g = g.values
print(
    "avg-best max measured",
    abs(d[~na]).max(),
    "gaps",
    abs(d[na]).max(),
    "sd in gap best/avg",
    np.sqrt(b["v"][g]).max(),
    sd[g].max(),
    "sd measured",
    sd[~na].mean(),
)
np.savez_compressed(
    "maps.npz",
    date=T.date.values.astype(str),
    y=y,
    best=b["f"],
    bsd=np.sqrt(b["v"]),
    avg=m,
    sd=sd,
    quick=b["quick"],
    slow=b["slow"],
    wave=b["wave"],
    waves=w[:, :366][:, :],
    na=na,
)
yr = b["wave"][:366]
dd = T.date.values[:366]
print("cycle max", yr.max(), dd[yr.argmax()], "min", yr.min(), dd[yr.argmin()])
