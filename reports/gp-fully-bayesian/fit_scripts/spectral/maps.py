from base import *
from scipy.special import expit

g = 0.05
ex = np.arange(-8.5, 8.7, g)
ny = np.arange(-2.2, 2.2001, g)
EE, NN = np.meshgrid(ex, ny)
Q = jnp.asarray(np.stack([EE.ravel(), NN.ravel()], 1))
shp = EE.shape
print(shp)
ok = ~np.isnan(sla)
X = jnp.asarray(XY[ok])
y = jnp.asarray((sla[ok] - MU) / SD)
p = pre(X, y, FULL)
BQ = basis(Q, FULL)


@jax.jit
def post(t):
    h = dict(zip(KEYS, t))
    s = amp(h, FULL)
    s2 = h["noise_var"]
    L = jnp.linalg.cholesky(jnp.eye(793) + s[:, None] * p["G"] * s / s2)
    w = cho_solve((L, True), s * p["b"] / s2)
    V = solve_triangular(L, (BQ * s).T, lower=True)
    return BQ @ (s * w), (V**2).sum(0)


out = dict(ex=ex, ny=ny)
F = np.load("g_full.npz")
D = F["fr"][::200]
t = time.time()
R = [post(jnp.asarray(d)) for d in D]
M = np.array([r[0] for r in R])
V = np.array([r[1] for r in R])
print("avg over", len(D), time.time() - t)
out["sla"] = (M.mean(0) * SD + MU).reshape(shp)
out["sla_sd"] = (np.sqrt(V.mean(0) + M.var(0)) * SD).reshape(shp)
m1, v1 = post(jnp.asarray(F["ml"]))
print(
    "vs ml max cm",
    abs(out["sla"].ravel() - np.asarray(m1) * SD - MU).max(),
    "sd ratio",
    np.median(out["sla_sd"].ravel() / np.sqrt(v1) / SD),
)
print(
    "sla map",
    out["sla"].min(),
    out["sla"].max(),
    "sd",
    np.quantile(out["sla_sd"], [0, 0.5, 0.99, 1]),
)


def con(f, Q, cell=1):  # container's fit: waves, constant, (years)
    z = np.load(A + f"fits/{f}.all.0.npz")
    G = dict(
        m=tuple(int(v) for v in z["sizes"]), L=tuple(float(v) for v in z["half_widths"])
    )
    h = dict(
        level_var=jnp.asarray(float(z["constant_prior_sd"][()]) ** 2),
        var=jnp.asarray(float(z["variance"][()])),
        ell_x=jnp.asarray(z["lengthscales"][0]),
        ell_y=jnp.asarray(z["lengthscales"][1]),
    )
    s = amp(h, G)
    B = np.asarray(basis(Q, G) * s)
    k = len(s)
    B = np.concatenate([B[:, 1:], B[:, :1]], 1)
    w = z["weights"]
    m = B @ w[:k] + float(z["centre"][()])
    L = z["precision_cholesky"][:k, :k]
    v = None
    if f in ("rain_bernoulli", "births_poisson"):
        v = np.asarray(
            (
                solve_triangular(
                    jnp.asarray(z["precision_cholesky"]), jnp.asarray(B).T, lower=True
                )
                ** 2
            ).sum(0)
        )
    return m, v, z


nod, ww = np.polynomial.hermite_e.hermegauss(20)
ww = ww / ww.sum()
m, v, z = con("rain_bernoulli", Q)
out["rain"] = (expit(m[:, None] + np.sqrt(v)[:, None] * nod) @ ww).reshape(shp)
print("rain", np.quantile(out["rain"], [0, 0.05, 0.5, 0.95, 1]))
a, _, _ = con("raw_student", Q)
b, _, _ = con("raw_gaussian", Q)
out["raw"] = a.reshape(shp)
out["rawdiff"] = (b - a).reshape(shp)
print(
    "student vs checked",
    np.sqrt(np.mean((a - out["sla"].ravel()) ** 2)),
    abs(a - out["sla"].ravel()).max(),
    "gauss vs checked",
    np.sqrt(np.mean((b - out["sla"].ravel()) ** 2)),
    abs(b - out["sla"].ravel()).max(),
    "diff",
    (b - a).min(),
    (b - a).max(),
)
S = pd.read_csv(A + "data/storms.csv")
Qs = jnp.asarray(S[["x_1000km", "y_1000km"]].to_numpy())
m, v, z = con("births_poisson", Qs)
rate = np.exp(m + v / 2)
print(
    "births rate per cell per 45 yr (whole sea cell)",
    np.quantile(rate, [0, 0.5, 0.95, 1]),
    "sum exp",
    (rate * S.sea_area).sum(),
    S.births.sum(),
)
out["births_rate"] = rate
H = pd.read_csv(A + "data/hottest_sea.csv")
u = H.groupby(["longitude", "latitude"], as_index=False)[
    ["x_1000km", "y_1000km"]
].first()
m, v, z = con("hottest_gev", jnp.asarray(u[["x_1000km", "y_1000km"]].to_numpy()))
yr = z["weights"][193:]
print(
    "years",
    yr.shape,
    dict(zip(range(2005, 2025), (yr * float(z["year_prior_sd"][()])).round(2))),
)
xi = float(z["shape"][()])
sc = float(z["scale"][()])
from scipy.special import gamma

out["hot"] = (
    m + yr.mean() * float(z["year_prior_sd"][()]) + sc * (gamma(1 - xi) - 1) / xi
)
out["hot_ll"] = u[["longitude", "latitude"]].to_numpy()
print(
    "hot",
    out["hot"].min(),
    out["hot"].max(),
    "cap",
    sc / abs(xi),
    "const idx",
    z["weights"][192],
)
np.savez("maps.npz", **out)
