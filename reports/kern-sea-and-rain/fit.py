"""The numbers of the page on kernel CCA. Half a minute on four cores."""

import json
import time

import numpy as np
from pair import CHOOSE, HERE, LEARN, correlation, months, near, shared

from geobench.tutorials.kernels import typical_distance
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LENGTHS = CONFIG["lengths"]  # in typical distances
PENALTIES = 10.0 ** np.arange(*CONFIG["penalties"])  # shares of the largest eigenvalue
PATH = 10.0 ** np.arange(*CONFIG["path"])  # for the figure
PAIRS = CONFIG[
    "pairs"
]  # the settings are chosen for the mean correlation of the first three
SHUFFLES, DRAWS = CONFIG["shuffles"], CONFIG["draws"]


def one_number(x, rain, learn, choose, test, boot):
    """The sea as one number: how warm it is in the Niño 3.4 box. A straight kernel can only make one pair of it."""
    out = {}
    for name, lengths in LENGTHS.items():
        A, B = (
            {k: (c := near(X[learn], k), c(X)) for k in lengths}
            for X in (x[:, None], rain)
        )
        tries = []
        for i, (a, Za) in A.items():
            for j, (b, Zb) in B.items():
                for penalty in PENALTIES:
                    u, v, _ = shared(a, b, penalty, 2)
                    P, Q = Za @ u, Zb @ v
                    tries.append(
                        (correlation(P[choose], Q[choose]).mean(), i, j, penalty, P, Q)
                    )
        _, i, j, penalty, P, Q = max(tries, key=lambda t: t[0])
        P, Q = P / P[learn].std(0), Q / Q[learn].std(0)
        sign = np.sign(P[x.argmax()])
        P, Q = P * sign, Q * sign
        out[name] = dict(
            lengths=[i, j], penalty=penalty,
            **{k: correlation(P[q], Q[q]).tolist() for k, q in dict(learn=learn, choose=choose, test=test).items()},
            spread=np.percentile([correlation(P[q], Q[q]) for q in boot], [5, 95], axis=0).tolist(),
            P=P.round(3).tolist(), Q=Q.round(2).tolist(),
        )  # fmt: skip
        print(
            "one number,", name, {k: v for k, v in out[name].items() if k not in "PQ"}
        )
    return out


if __name__ == "__main__":
    began = time.perf_counter()
    d = months()
    sea, rain = (d[k]["X"] * d[k]["area"] for k in ("sea", "rain"))
    learn, choose, test = (
        d["year"] < LEARN,
        (d["year"] >= LEARN) & (d["year"] < CHOOSE),
        d["year"] >= CHOOSE,
    )
    box = (
        (abs(d["sea"]["lat"]) <= 5)
        & (d["sea"]["lon"] >= 190)
        & (d["sea"]["lon"] <= 240)
    )
    nino = d["sea"]["X"][:, box].mean(1)
    said = dict(
        months=[int(q.sum()) for q in (learn, choose, test)],
        cells=[sea.shape[1], rain.shape[1]],
        typical=[float(typical_distance(x[learn])) for x in (sea, rain)],
        nino=nino.round(2).tolist(),
    )
    years = np.unique(
        d["year"][test]
    )  # whole years are drawn, because one month is like the next
    boot = [
        np.concatenate([np.flatnonzero(d["year"] == y) for y in ys])
        for ys in np.random.default_rng(CONFIG["seed_draws"]).choice(
            years, (DRAWS, len(years))
        )
    ]
    said["one"] = one_number(nino, rain, learn, choose, test, boot)
    # the rain of all months, on the equator, for months in which the box was about so much warmer than normal
    said["steps"], lat, lon = (
        [-2, -1.2, -0.6, 0, 0.6, 1.2, 2, 2.6],
        d["rain"]["lat"],
        d["rain"]["lon"],
    )
    for name, (west, east) in dict(west=(150, 170), middle=(190, 240)).items():
        there = d["rain"]["X"][:, (abs(lat) <= 5) & (lon >= west) & (lon <= east)].mean(
            1
        )
        said[name] = [
            float(there[abs(nino - step) < 0.4].mean()) for step in said["steps"]
        ]
        print(name, np.round(said[name], 1))
    drawn = {}
    for name, lengths in LENGTHS.items():
        A, B = (
            {k: (c := near(x[learn], k), c(x)) for k in lengths} for x in (sea, rain)
        )
        tries = []
        for i, (a, Za) in A.items():
            for j, (b, Zb) in B.items():
                for penalty in PENALTIES:
                    u, v, promised = shared(a, b, penalty)
                    P, Q = Za @ u, Zb @ v
                    tries.append(
                        (
                            correlation(P[choose], Q[choose])[:PAIRS].mean(),
                            i,
                            j,
                            penalty,
                            promised,
                            P,
                            Q,
                        )
                    )
        _, i, j, penalty, promised, P, Q = max(tries, key=lambda t: t[0])
        P, Q = P / P[learn].std(0), Q / Q[learn].std(0)
        sign = np.sign(correlation(P[learn], nino[learn, None]))
        P, Q = P * sign, Q * sign
        drawn[name] = np.array([correlation(P[q], Q[q]) for q in boot])
        # one penalty after the other, for the right years and for rain from wrong years
        (a, Za), (b, Zb) = A[i], B[j]
        path = dict(right=[], new=[], wrong=[], wrong_new=[])
        for p in PATH:
            u, v, _ = shared(a, b, p)
            path["right"].append(correlation((Za @ u)[learn], (Zb @ v)[learn])[:PAIRS])
            path["new"].append(correlation((Za @ u)[test], (Zb @ v)[test])[:PAIRS])
        rng, years = np.random.default_rng(CONFIG["seed_shuffles"]), learn.sum() // 12
        for _ in range(SHUFFLES):
            ring, other = rng.permutation(years), np.empty(years, int)
            other[ring] = np.roll(ring, 1)  # no year keeps its own rain
            c = near(
                rain[learn].reshape(years, 12, -1)[other].reshape(learn.sum(), -1), j
            )
            Zc, one = c(rain[test]), []
            for p in PATH:
                u, v, _ = shared(a, c, p)
                one.append(
                    [
                        correlation(a.scores @ u, c.scores @ v)[:PAIRS],
                        correlation(Za[test] @ u, Zc @ v)[:PAIRS],
                    ]
                )
            path["wrong"].append([o[0] for o in one])
            path["wrong_new"].append([o[1] for o in one])
        fields = {}
        for field, S in (("sea", P), ("rain", Q)):
            X = d[field]["X"][learn]
            fields[field] = [
                correlation(X, S[learn, m][:, None]).round(2).tolist() for m in range(4)
            ]
        said[name] = dict(
            lengths=[i, j], penalty=penalty, promised=promised.tolist(),
            **{k: correlation(P[q], Q[q]).tolist() for k, q in dict(learn=learn, choose=choose, test=test).items()},
            spread=np.percentile(drawn[name], [5, 95], axis=0).tolist(),
            nino=correlation(P[learn], nino[learn, None]).tolist(),
            path={k: np.mean(v, 0).tolist() if k.startswith("wrong") else np.array(v).tolist() for k, v in path.items()},
            wrong_spread=np.std(path["wrong_new"], 0).tolist(),
            P=P[:, :4].round(2).tolist(), Q=Q[:, :4].round(2).tolist(), fields=fields,
        )  # fmt: skip
        s = said[name]
        print(
            name,
            s["lengths"],
            round(penalty, 5),
            *(
                f"{k} {np.round(s[k], 2)}"
                for k in ("promised", "learn", "choose", "test", "nino")
            ),
            np.round(s["spread"], 2).tolist(),
            round(time.perf_counter() - began),
            "s",
        )
        for k in ("right", "new", "wrong", "wrong_new"):
            print("  ", k, np.round(np.array(s["path"][k])[:, 0], 2).tolist())
    gain = drawn["rbf"] - drawn["linear"]
    said["gain"] = np.percentile(gain, [5, 50, 95], axis=0).tolist()
    print("gain", np.round(said["gain"], 2).tolist())
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/pair.json").write_text(json.dumps(said) + "\n")
    print(said["months"], said["cells"], said["typical"], round(said["seconds"]), "s")
