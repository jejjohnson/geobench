from base import *

k = make("wet")
g = np.load(G + "data/us_grid.npz")
e, n, L = g["east_km"][::2], g["north_km"][::2], g["is_land"][::2, ::2]
EE, NN = np.meshgrid(e, n)
at = np.stack([EE[L], NN[L]], 1)
r = lgm.inla(k["M"], k["d"], integration="auto", theta_init=init(k), theta_tol=1e-2)
t0 = time.time()
new = {"field": at - k["corner"], "offset": np.zeros(len(at))}
M, V = [], []
A2 = k["M"].projector(new)
for i, p in enumerate(r.theta_points):
    c = k["M"].prior.condition_nongauss(
        k["M"].unflatten(p), lgm.Bernoulli(), k["d"], projector=k["A"]
    )
    m, v = c.predict(new)
    M.append(np.asarray(m))
    V.append(np.asarray(v))
    print(i, time.time() - t0, flush=True)
np.savez("out/wetmap.npz", m=M, v=V, w=r.theta_weights)
