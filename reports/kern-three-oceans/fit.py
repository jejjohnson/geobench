"""The numbers of the page on groups. Three minutes."""

import json
import time

import numpy as np
from groups import (
    HERE,
    NORTH,
    SOUTH,
    distances,
    draw,
    graph,
    halves,
    kernel_kmeans,
    leading,
    mixture,
    named,
    normal,
    one_by_one,
    right,
    seas,
    spectral,
    to_means,
    vote,
)

from geobench.tutorials.kernels import rbf
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
N, K, NEAR = (
    CONFIG["samples"],
    CONFIG["groups"],
    CONFIG["near"],
)  # samples, groups and neighbours of the main run
DRAWS = CONFIG["draws"]
LENGTHS = CONFIG["lengths"]  # of the RBF, on standardized salinity and temperature
NEIGHBOURS = CONFIG["neighbours"]
SALT = CONFIG["salt"]  # how many times more a salinity counts
GROUPS = range(*CONFIG["many"])
STARTS, MOVES = (
    CONFIG["starts"],
    CONFIG["moves"],
)  # random starts of k-means, and of the slower search on the graph
HALVES = CONFIG["halves"]  # pairs of halves for the stability


def table(D, n):
    return normal(graph(D, n))


def learn(d, rng):
    """Half of the floats of each sea, to learn from."""
    chosen = [
        rng.choice(
            f := np.unique(d["float"][d["sea"] == c]), len(f) // 2, replace=False
        )
        for c in range(K)
    ]
    return np.isin(d["float"], np.concatenate(chosen))


def one(d, seed, equal=True):
    """Every method on one draw of the samples."""
    rng = np.random.default_rng(seed)
    old = learn(d, rng)
    X, sea = draw(d, old, N, rng, equal)
    mean, sd = X.mean(0), X.std(0)
    Z = (X - mean) / sd
    D = distances(Z, Z)
    out = {"k-means": right(kernel_kmeans(Z @ Z.T, K, rng)[0], sea)}
    for times in SALT:
        Q = Z * [times, 1]
        out[f"k-means, salinity x {times}"] = right(
            kernel_kmeans(Q @ Q.T, K, rng)[0], sea
        )
    out["mixture"] = right(mixture(Z, K, rng), sea)
    out["RBF"] = {
        length: right(kernel_kmeans(rbf(Z, Z, length), K, rng)[0], sea)
        for length in LENGTHS
    }
    out["RBF, spectral"] = {
        length: right(spectral(leading(normal(rbf(Z, Z, length)))[1], K, rng), sea)
        for length in LENGTHS
    }
    out["graph"] = {}
    for n in NEIGHBOURS:
        values, U = leading(table(D, n))
        found = spectral(U, K, rng)
        out["graph"][n] = dict(
            right=right(found, sea), pieces=int((values > 1 - 1e-9).sum())
        )
        if n == NEAR:
            out["values"], best, vectors = (1 - values).tolist(), found, U
    # samples and whole profiles of floats that we have not seen
    T, S, truth = d["T"][~old], d["S"][~old], d["sea"][~old]
    said = vote(
        Z, named(best, sea), (np.c_[S.ravel(), T.ravel()] - mean) / sd, NEAR
    ).reshape(S.shape)
    whole = np.stack([(said == c).sum(1) for c in range(K)], 1).argmax(1)
    share = lambda v: [float(v[truth == c].mean()) for c in range(K)]
    out["new"] = dict(
        samples=share((said == truth[:, None]).mean(1)),
        profiles=share(whole == truth),
        many=[int((truth == c).sum()) for c in range(K)],
    )
    # do two halves of the samples give the same groups?
    out["stable"] = {k: halves(D, k, NEAR // 2, rng, HALVES) for k in GROUPS}
    return out, dict(X=X, Z=Z, D=D, sea=sea, best=best, U=vectors, rng=rng)


if __name__ == "__main__":
    began = time.perf_counter()
    d = seas()
    said = dict(
        n=N,
        near=NEAR,
        seas=list(NORTH),
        profiles=[int((d["sea"] == c).sum()) for c in range(K)],
        floats=[len(np.unique(d["float"][d["sea"] == c])) for c in range(K)],
    )
    draws = [one(d, seed) for seed in range(DRAWS)]
    said["draws"] = [out for out, _ in draws]
    said["as they come"] = [
        one(d, 100 + seed, equal=False)[0] for seed in range(CONFIG["as_they_come"])
    ]
    said["south"] = []
    for seed in range(CONFIG["south"]):
        X, sea = draw(
            s := seas(SOUTH),
            np.full(len(s["sea"]), True),
            N,
            rng := np.random.default_rng(seed),
        )
        Z = (X - X.mean(0)) / X.std(0)
        D = distances(Z, Z)
        said["south"].append(
            dict(
                graph=right(spectral(leading(table(D, NEAR))[1], K, rng), sea),
                stable=halves(D, K, NEAR // 2, rng, HALVES),
                means=right(kernel_kmeans(Z @ Z.T, K, rng)[0], sea),
            )
        )

    # the draw of the figures
    m = draws[0][1]
    Z, D, sea, rng = m["Z"], m["D"], m["sea"], np.random.default_rng(CONFIG["seed"])
    show = dict(
        X=m["X"].tolist(), sea=sea.tolist(), graph={}, values=draws[0][0]["values"]
    )
    ends = np.array(kernel_kmeans(Z @ Z.T, K, rng, STARTS)[1])
    said["starts"] = dict(
        best=ends.min(),
        share=float((ends < 1.001 * ends.min()).mean()),
        worst=ends.max(),
    )
    # is the goal of kernel k-means the right one? The sum for the groups it finds, and for the true seas
    said["goal"] = {}
    for length in LENGTHS:
        G = rbf(Z, Z, length)
        found, sums = kernel_kmeans(G, K, rng)
        said["goal"][length] = dict(
            found=min(sums),
            seas=float(to_means(G, sea, K)[np.arange(N), sea].sum()),
            right=right(found, sea),
        )
        show.setdefault("RBF", {})[length] = named(found, sea).tolist()
    # the table of the graph as a kernel: how much of the bound does each way of grouping reach?
    M = table(D, NEAR)
    reach = lambda a: float(
        sum(M[np.ix_(a == c, a == c)].sum() / (a == c).sum() for c in range(K))
    )
    ends = {
        "random": [one_by_one(M, rng.permutation(N) % K, K, rng) for _ in range(MOVES)],
        "k-means": [one_by_one(M, kernel_kmeans(Z @ Z.T, K, rng)[0], K, rng)],
        "spectral": [one_by_one(M, m["best"], K, rng)],
    }
    said["reach"] = dict(
        bound=float(leading(M)[0][:K].sum()),
        spectral=reach(m["best"]),
        seas=reach(sea),
        **{
            f"from {way}": [(reach(a), right(a, sea)) for a in found]
            for way, found in ends.items()
        },
    )
    for n in NEIGHBOURS:
        show["graph"][n] = named(
            spectral(leading(table(D, n))[1], K, rng), sea
        ).tolist()
    show["groups"] = {k: named(spectral(m["U"], k, rng), sea).tolist() for k in GROUPS}
    show["means"] = named(kernel_kmeans(Z @ Z.T, K, rng)[0], sea).tolist()
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/groups.json").write_text(json.dumps(said | {"shown": show}) + "\n")

    spread = lambda v: f"{np.mean(v):.3f} [{np.min(v):.3f}, {np.max(v):.3f}]"
    print(said["profiles"], said["floats"])
    for part in ("draws", "as they come"):
        print(part)
        for key in ("k-means", *[f"k-means, salinity x {t}" for t in SALT], "mixture"):
            print("  ", key, spread([o[key] for o in said[part]]))
        for key in ("RBF", "RBF, spectral"):
            print(
                "  ",
                key,
                {
                    length: spread([o[key][length] for o in said[part]])
                    for length in LENGTHS
                },
            )
        print(
            "   graph",
            {
                n: spread([o["graph"][n]["right"] for o in said[part]])
                + str([o["graph"][n]["pieces"] for o in said[part]])
                for n in NEIGHBOURS
            },
        )
        print(
            "   stable",
            {k: spread([o["stable"][k] for o in said[part]]) for k in GROUPS},
        )
        print(
            "   new samples",
            np.mean([o["new"]["samples"] for o in said[part]], 0).round(3),
            "profiles",
            np.mean([o["new"]["profiles"] for o in said[part]], 0).round(3),
            said[part][0]["new"]["many"],
        )
    print("values", np.round([o["values"] for o in said["draws"]], 4)[:4])
    print({k: said[k] for k in ("south", "starts", "goal")})
    print(said["reach"])
    print(round(said["seconds"], 1), "s")
