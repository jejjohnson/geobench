"""The numbers of the page on manifold learning. Some seconds."""

import json
import time

import numpy as np
from order import EDDIES, HERE, Components, distances, eddy, eigenmap, graph, linear, pieces, ranks, typical

STEP, K = 5, 3  # days between two maps that we learn from, and neighbours
LENGTHS = 0.1, 0.2, 0.3, 0.5, 1.0, 2.0  # of the RBF, in typical distances
SHOWN = 0.5  # the length in the figures
NEIGHBOURS, STEPS = range(1, 21), (1, 2, 5, 10, 15, 20, 30)
MANY = 3, 5, 10, 20, 30  # components of PCA before the linear projection


def off(old, day, new, truth):
    """How many days a new map is off, if we read its date from the old maps with a line between them."""
    q = np.argsort(old)
    return np.interp(new, old[q], day[q]) - truth


if __name__ == "__main__":
    began = time.perf_counter()
    said = dict(eddies={}, step=STEP, k=K)
    for name in EDDIES:
        day, X, _ = eddy(name)
        A, when = X[::STEP], day[::STEP]
        rest = np.arange(len(X)) % STEP > 0
        rest &= np.arange(len(X)) < (len(A) - 1) * STEP
        D = distances(A, A)
        pca = Components(A, 30)
        W = graph(D, K)
        values, Y = eigenmap(W)
        order = {"PCA": ranks(pca.Z[:, 0], when), "PCA, angle": ranks(np.arctan2(pca.Z[:, 1], pca.Z[:, 0]), when)}
        bent = {length: Components(A, 2, length * typical(A)).Z for length in LENGTHS}
        order["RBF"] = {length: ranks(Z[:, 0], when) for length, Z in bent.items()}
        order["graph"] = ranks(Y[:, 0], when)
        # the whole Gulf also rises and falls with the seasons: is this what they see?
        flat = A - A.mean(1, keepdims=True)
        order["level"] = float(abs(np.corrcoef(pca.Z[:, 0], A.mean(1))[0, 1]))
        order["without the mean level"] = dict(PCA=ranks(Components(flat, 1).Z[:, 0], when), graph=ranks(eigenmap(graph(distances(flat, flat), K))[1][:, 0], when))
        # the same coordinate from a kernel: the largest component of the pseudo-inverse of the Laplacian
        L = np.diag(W.sum(1)) - W
        low, U = np.linalg.eigh(L)
        inverse = np.linalg.pinv(L, hermitian=True)
        high, V = np.linalg.eigh(inverse)
        order["commute time"] = ranks(V[:, -1], when)
        assert np.allclose(high[-1] * low[1], 1) and np.allclose(abs(V[:, -1] @ U[:, 1]), 1) and np.allclose(inverse.sum(0), 0)
        # new maps: a mean of the nearest old ones, or a linear map
        near = np.sort(distances(X[rest], A), 1)[:, K, None]
        w = np.maximum(near - distances(X[rest], A), 0)
        placed = {"neighbours": w @ Y[:, 0] / w.sum(1)}
        for many in MANY:
            if many < len(A) - 1:
                a = linear(pca.Z[:, :many], W)[:, 0]
                placed[f"linear {many}"] = (pca.Z[:, :many] @ a, pca(X[rest])[:, :many] @ a)
        new = {}
        for way, p in placed.items():
            old, p = (Y[:, 0], p) if way == "neighbours" else p
            e = off(old, when, p, day[rest])
            new[way] = dict(order=ranks(p, day[rest]), old=ranks(old, when), days=float(np.median(abs(e))), worst=float(np.percentile(abs(e), 90)))
        e = when[distances(X[rest], A).argmin(1)] - day[rest]
        new["date of the nearest"] = dict(days=float(np.median(abs(e))), worst=float(np.percentile(abs(e), 90)))
        said["eddies"][name] = dict(maps=len(A), new=int(rest.sum()), cells=X.shape[1], share=pca.share[:4].tolist(), order=order, placed=new, value=values[0], bridge=float((abs(np.subtract.outer(when, when)) * W).max()))
        print(name, len(A), int(rest.sum()), X.shape[1], {k: np.round(v, 3) if not isinstance(v, dict) else {a: round(b, 2) for a, b in v.items()} for k, v in order.items()}, "farthest edge", said["eddies"][name]["bridge"])
        for way, e in new.items():
            print("   ", way, {k: round(v, 3) for k, v in e.items()})
        said["eddies"][name]["by k"] = [dict(k=k, pieces=pieces(graph(D, k)), order=ranks(eigenmap(graph(D, k))[1][:, 0], when) if pieces(graph(D, k)) == 1 else None) for k in NEIGHBOURS]
        said["eddies"][name]["by step"] = [dict(step=s, maps=len(X[::s]), pieces=pieces(g := graph(distances(X[::s], X[::s]), K)), order=ranks(eigenmap(g)[1][:, 0], day[::s]) if pieces(g) == 1 else None) for s in STEPS]
        g = [graph(distances(X[i::30], X[i::30]), 2) for i in range(30)]  # a map a month and two neighbours, for each first day
        said["eddies"][name]["monthly"] = [ranks(eigenmap(w)[1][:, 0], day[i::30]) for i, w in enumerate(g) if pieces(w) == 1]
        print("    monthly", len(said["eddies"][name]["monthly"]), np.percentile(said["eddies"][name]["monthly"], [0, 50, 100]).round(2))
        for by in ("by k", "by step"):
            print("   ", by, [(e.get("k", e.get("step")), e["pieces"], e["order"] and round(e["order"], 2)) for e in said["eddies"][name][by]])
        if name == "2020":
            flip = lambda v: v * np.sign(np.corrcoef(v, when)[0, 1])
            said["shown"] = dict(
                day=when.tolist(), PCA=np.c_[flip(pca.Z[:, 0]), pca.Z[:, 1]].tolist(), RBF=np.c_[flip(bent[SHOWN][:, 0]), bent[SHOWN][:, 1]].tolist(),
                graph=np.c_[flip(Y[:, 0]), Y[:, 1]].tolist(), by_k=[flip(eigenmap(graph(D, k))[1][:, 0]).tolist() for k in NEIGHBOURS], distances=D.round(1).tolist(),
                new=dict(day=day[rest].tolist(), coordinate=Y[:, 0].tolist(), neighbours=placed["neighbours"].tolist(), linear={m: [placed[f"linear {m}"][0].tolist(), placed[f"linear {m}"][1].tolist()] for m in (10, 30)}),
            )  # fmt: skip
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/order.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"], 1), "s")
