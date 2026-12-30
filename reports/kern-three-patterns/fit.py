"""The numbers of the page on kernels from features."""

import json

import numpy as np
from basis import (
    HERE,
    CENTRE,
    RATIO,
    SEEN,
    SPLIT,
    Patterns,
    box_sines,
    cruises,
    fill,
    from_features,
    legendre,
    profiles,
    projection,
    rbf_spectrum,
    year_weights,
)
from scipy.optimize import minimize
from geobench.tutorials.runs import rms
from geobench.tutorials.kernels import KERNELS, KernelRidge, yearly_waves


def series():
    """The largest error in any entry of the kernel matrix, for more and more features."""
    t, x, inside = (
        np.linspace(0, 1, 101),
        np.linspace(-1, 1, 101),
        np.linspace(-0.5, 0.5, 51),
    )
    worst = lambda k, exact, x: float(abs(k(x, x) - exact(x, x)).max())
    periodic, rbf = (
        (lambda ell: lambda a, b: KERNELS["periodic"](a, b, ell)),
        (lambda a, b: KERNELS["rbf"](a, b, 0.2)),
    )
    waves = {
        ell: [
            worst(
                from_features(lambda s, K=K: yearly_waves(s, K), year_weights(ell, K)),
                periodic(ell),
                t,
            )
            for K in range(1, 13)
        ]
        for ell in (0.5, 1, 2)
    }
    sines = lambda M, half: from_features(
        lambda s: box_sines(s, M, half)[0], rbf_spectrum(box_sines(x, M, half)[1], 0.2)
    )
    box = {
        name: [worst(sines(M, half), rbf, where) for M in (5, 10, 20, 40, 80)]
        for name, half, where in (
            ("tight", 1.0, x),
            ("tight_middle", 1.0, inside),
            ("wide", 1.6, x),
        )
    }
    full, diagonal = [], []
    for M in range(1, 31):
        S = projection(rbf, M)
        full.append(worst(from_features(lambda s, M=M: legendre(s, M), S), rbf, x))
        diagonal.append(
            worst(from_features(lambda s, M=M: legendre(s, M), np.diag(S)), rbf, x)
        )
    return dict(waves=waves, box=box, legendre=dict(full=full, diagonal=diagonal))


def list_lengths():
    """Later cruises at 10 m from a ridge fit with 2 or 12 waves of a year, with equal weights and with those of the periodic kernel."""
    year, value, mine = cruises()
    x, out = year - CENTRE, {}
    for K in (2, 12):
        for word, q in (
            ("equal", np.full(2 * K + 1, 1 / (K + 1))),
            ("periodic", year_weights(0.5, K)),
        ):
            f = KernelRidge(
                from_features(lambda s, K=K: yearly_waves(s, K), q),
                x[mine],
                value[mine],
                RATIO,
            )
            out[f"{word}_{K}"] = rms(f(x[~mine]) - value[~mine])
    return out


def patterns():
    """Profiles of later cruises from two of their ten depths."""
    z, year, value = profiles()
    old, new = value[year < SPLIT], value[year >= SPLIT]
    seen = np.flatnonzero(np.isin(z, SEEN))
    hidden = np.flatnonzero(~np.isin(z, SEEN))
    P = Patterns(old)
    off = lambda guess, truth: rms((guess - truth)[:, hidden])
    count = range(1, 8)
    later = [off(fill(*P.kernel(R), P.mean, seen, new), new) for R in count]
    # how many patterns? each fitted cruise from the patterns of the others
    left = [
        rms(
            [
                fill(*Q.kernel(R), Q.mean, seen, old[[n]])[0, hidden] - old[n, hidden]
                for n in range(len(old))
                for Q in [Patterns(np.delete(old, n, 0))]
            ]
        )
        for R in count
    ]
    # a third thermometer at 20 m, and the same seven depths without it
    more, rest = np.sort(np.r_[seen, list(z).index(20)]), hidden[z[hidden] != 20]
    third = {
        word: rms((fill(*P.kernel(3), P.mean, where, new) - new)[:, rest])
        for word, where in (("two", seen), ("three", more))
    }
    # the rival of the last page: an RBF over doublings of the depth, alone and with an amplitude
    twice = np.log2(z / z[0])
    C = (old - P.mean).T @ (old - P.mean)

    def rbf(t):
        size, ell, noise, fade, floor = np.exp(t)
        a = np.exp(-fade * twice)
        return size**2 * np.outer(a, a) * KERNELS["rbf"](twice, twice, ell), np.diag(
            (noise * a) ** 2 + floor**2
        )

    def loss(t):
        S = sum(rbf(t))
        return 0.5 * len(old) * np.linalg.slogdet(S)[1] + 0.5 * np.sum(
            np.linalg.inv(S) * C
        )

    out = {}
    for name, start, free in (
        ("rbf", [2, 1, 0.1, 1e-9, 1e-9], [0, 1, 2]),
        ("fading", [3, 1, 1, 0.8, 0.03], range(5)),
    ):
        t = np.log(start)
        full = lambda q, t=t, free=free: np.r_[
            [q[list(free).index(i)] if i in free else t[i] for i in range(5)]
        ]
        found = np.exp(
            full(
                minimize(
                    lambda q, full=full: loss(full(q)), t[list(free)], method="L-BFGS-B"
                ).x
            )
        )
        found = [float(f"{v:.2g}") for v in found]
        K, N = rbf(np.log(found))
        G = np.linalg.solve((K + N)[np.ix_(seen, seen)], (new - P.mean)[:, seen].T)
        guess = P.mean + (K[:, seen] @ G).T
        each = lambda g: np.square(g - new)[:, hidden].mean(1)
        closer = int(
            (each(fill(*P.kernel(3), P.mean, seen, new)) < each(guess)).sum()
        )  # cruises on which three patterns are nearer
        out[name] = dict(
            settings=found,
            evidence=-float(loss(np.log(found)) + 0.5 * old.size * np.log(2 * np.pi)),
            later=off(guess, new),
            closer=closer,
        )
    line = np.array([np.interp(twice, twice[seen], v[seen]) for v in new])
    return dict(
        depth=z.tolist(),
        mean=P.mean.tolist(),
        shape=P.shape.tolist(),
        variance=P.variance.tolist(),
        fitted=len(old),
        later=len(new),
        share=np.cumsum(P.variance / P.variance.sum()).tolist(),
        third=third,
        error=dict(
            later=later,
            left=left,
            mean=off(np.tile(P.mean, (len(new), 1)), new),
            line=off(line, new),
            **out,
        ),
    )


if __name__ == "__main__":
    said = dict(series=series(), cruises=list_lengths(), patterns=patterns())
    (HERE / "fits/basis.json").write_text(json.dumps(said, indent=1) + "\n")
    for k, v in said["series"].items():
        print(k, {a: np.round(b, 4).tolist() for a, b in v.items()})
    print(said["cruises"])
    print(
        {
            k: v
            for k, v in said["patterns"].items()
            if k not in ("shape", "mean", "depth")
        }
    )
