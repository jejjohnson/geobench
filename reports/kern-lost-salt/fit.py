"""The numbers of the page on what looks unusual. Two and a half minutes on four cores."""

import json
import time

import numpy as np
from salt import HERE, LEARN, found, loglikelihood, one_class, readings, scores, split

from geobench.tutorials.kernels import rbf
from geobench.tutorials.runs import median_seconds, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
N, OUTSIDE, DRAWS, LENGTHS = (
    CONFIG["samples"],
    CONFIG["outside"],
    CONFIG["draws"],
    CONFIG["lengths"],
)
SHARES, ROOM, RIDGE = CONFIG["shares"], CONFIG["room"], CONFIG["ridge"]
ALARMS, CURVE = CONFIG["alarms"], np.linspace(*CONFIG["curve"])
OCEANS = {"Pacific": "pacific_ocean", "Atlantic": "atlantic_ocean"}


def some(rows, many, rng):
    rows = np.flatnonzero(rows)
    return rng.choice(rows, min(many, len(rows)), replace=False)


def groups_of(d, rows):
    """The profile (float and date) of each row."""
    return np.unique(
        np.stack([d["float"][rows], d["date"][rows]], 1), axis=0, return_inverse=True
    )[1].ravel()


def one(name, seed, dirt=0.0, full=True):
    """One draw: learn from good samples of half of the early floats, choose lengths on the other half, and test on new floats."""
    d = readings(name)
    rng = np.random.default_rng(seed)
    learn, choose, new = split(d, rng)
    i = some(learn, N, rng)
    if dirt:
        # rejected ones of the same floats, so that `choose` stays unseen
        own = np.isin(d["float"], d["float"][learn])
        early = d["bad"] & own & (d["year"] >= LEARN[0]) & (d["year"] <= LEARN[1])
        i = np.r_[i[round(dirt * N) :], some(early, round(dirt * N), rng)]
    held = some(choose, 5 * N, rng)
    X, bad = d["X"], d["bad"][new]
    mean, sd = X[i].mean(0), X[i].std(0)
    Z, H, T = ((X[rows] - mean) / sd for rows in (i, held, np.flatnonzero(new)))
    said, normal = (
        scores(Z, T, LENGTHS, OUTSIDE, RIDGE),
        scores(Z, H, LENGTHS, OUTSIDE, RIDGE),
    )
    # the lengths, from good samples alone
    beyond = {
        length: float((normal["one-class", length] > 0).mean()) for length in LENGTHS
    }
    chosen = {
        "one-class": next(
            (length for length in LENGTHS if beyond[length] <= ROOM * OUTSIDE),
            LENGTHS[-1],
        )
    }
    likely = {length: loglikelihood(Z, H, length) for length in LENGTHS}
    chosen["density"] = max(likely, key=likely.get)
    name = lambda key: " ".join(map(str, key)) if isinstance(key, tuple) else key
    out = dict(
        chosen=chosen,
        beyond=beyond,
        likely=likely,
        bad=int(bad.sum()),
        good=int((~bad).sum()),
        floats=len(np.unique(d["float"][new][bad])),
    )
    out["found"] = {
        name(key): [found(v, bad, a) for a in ALARMS] for key, v in said.items()
    }
    line = said["one-class", chosen["one-class"]]
    out["boundary"] = dict(
        good=float((line[~bad] > 0).mean()),
        bad=float((line[bad] > 0).mean()),
        held=beyond[chosen["one-class"]],
    )
    if not full:
        return out
    # by pressure, and whole profiles: the middle score of a profile with enough readings
    layer = np.digitize(d["pressure"][new], CONFIG["depths"], right=True)
    limit = {key: np.quantile(said[key][~bad], 1 - OUTSIDE) for key in said}
    keys = {
        "ellipse": "ellipse",
        "one-class": ("one-class", chosen["one-class"]),
        "density": ("density", chosen["density"]),
    }
    out["by pressure"] = {
        k: [
            float((said[key][bad & q] > limit[key]).mean())
            for q in (layer == j for j in range(len(CONFIG["depths"]) + 1))
        ]
        for k, key in keys.items()
    }
    g = groups_of(d, np.flatnonzero(new))
    many = np.bincount(g)
    wrong = np.bincount(g, bad) / many > 0.5
    use = many >= CONFIG["profile"]
    middle = {
        k: np.array(
            [
                np.median(v)
                for v in np.split(
                    said[key][np.argsort(g, kind="stable")], np.cumsum(many)[:-1]
                )
            ]
        )[use]
        for k, key in keys.items()
    }
    out["profiles"] = dict(
        bad=int(wrong[use].sum()),
        good=int((~wrong[use]).sum()),
        **{k: found(v, wrong[use], OUTSIDE) for k, v in middle.items()},
    )
    # does the share outside come out as planned?
    K = rbf(Z, Z, chosen["one-class"])
    out["planned"] = []
    for share in SHARES:
        a, threshold = one_class(K, share)
        inside = K @ a
        out["planned"].append(
            dict(
                share=share,
                old=float((inside < threshold - 1e-6).mean()),
                support=float((a > 0).mean()),
                held=float((rbf(H, Z, chosen["one-class"]) @ a < threshold).mean()),
                new=float(
                    (rbf(T[~bad], Z, chosen["one-class"]) @ a < threshold).mean()
                ),
            )
        )
    curve = {
        k: [
            found(said[key], bad, a)
            if a
            else float((said[key][bad] > said[key][~bad].max()).mean())
            for a in CURVE
        ]
        for k, key in (keys | {"salinity": "salinity"}).items()
    }
    return out | dict(curve=curve)


def figures(d, chosen):
    """What the figures show: one draw with fewer samples, and the three rules at 5 % false alarms as maps."""
    rng = np.random.default_rng(0)
    learn, _, new = split(d, rng)
    big, bad = some(learn, N, rng), d["bad"][new]
    X = d["X"]
    mean, sd = X[big].mean(0), X[big].std(0)
    rows = np.flatnonzero(new)
    T, Z = (X[rows] - mean) / sd, (X[big] - mean) / sd
    s, t = (
        np.linspace(low, high, many)
        for low, high, many in zip(
            *np.transpose(CONFIG["view"]), CONFIG["grid"], strict=True
        )
    )
    G = (np.stack(np.meshgrid(s, t), -1).reshape(-1, 2) - mean) / sd
    lengths = tuple(set(chosen.values()))
    test, grid = (
        scores(Z, T, lengths, OUTSIDE, RIDGE),
        scores(Z, G, lengths, OUTSIDE, RIDGE),
    )
    keys = {
        "salinity": "salinity",
        "ellipse": "ellipse",
        "density": ("density", chosen["density"]),
        "one-class": ("one-class", chosen["one-class"]),
    }
    maps = {
        k: (grid[key] > np.quantile(test[key][~bad], 1 - OUTSIDE)).astype(int).tolist()
        for k, key in keys.items()
    }
    caught = {k: found(test[key], bad, OUTSIDE) for k, key in keys.items()}
    pick = lambda q: X[rows[some(q, CONFIG["tests"], rng)]].tolist()
    return dict(
        learn=X[big[: CONFIG["shown"]]].tolist(),
        good=pick(~bad),
        bad=pick(bad),
        maps=maps,
        caught=caught,
        lengths=chosen,
        salt=s.tolist(),
        warm=t.tolist(),
        mean=mean.tolist(),
        sd=sd.tolist(),
    )


if __name__ == "__main__":
    began = time.perf_counter()
    said = dict(alarms=ALARMS, curve=CURVE.tolist(), shares=SHARES, oceans={})
    for ocean, name in OCEANS.items():
        d = readings(name)
        early = (d["year"] >= LEARN[0]) & (d["year"] <= LEARN[1]) & ~d["bad"]
        said["oceans"][ocean] = run_jobs(one, [(name, seed) for seed in range(DRAWS)])
        said.setdefault("counts", {})[ocean] = dict(
            readings=len(d["bad"]),
            rejected=int(d["bad"].sum()),
            early=len(np.unique(d["float"][early])),
        )
        if ocean == "Pacific":
            said["dirt"] = {
                share: run_jobs(
                    one,
                    [
                        (name, seed, share, False)
                        for seed in range(CONFIG["dirty_draws"])
                    ],
                )
                for share in CONFIG["dirt"]
            }
            picks = (
                [o["chosen"]["one-class"] for o in said["oceans"][ocean]],
                [o["chosen"]["density"] for o in said["oceans"][ocean]],
            )
            said["shown"] = figures(
                d,
                dict(
                    zip(
                        ("one-class", "density"),
                        (max(set(p), key=p.count) for p in picks),
                        strict=True,
                    )
                ),
            )
            Z = d["X"][some(early, max(CONFIG["sizes"]), np.random.default_rng(0))]
            Z = (Z - Z.mean(0)) / Z.std(0)
            said["times"] = {
                n: median_seconds(
                    lambda n=n: one_class(rbf(Z[:n], Z[:n], 0.4), OUTSIDE), at_least=0.2
                )
                for n in CONFIG["sizes"]
            }
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/salt.json").write_text(json.dumps(said) + "\n")

    spread = lambda v: f"{np.mean(v):.3f} [{np.min(v):.3f}, {np.max(v):.3f}]"
    print(said["counts"], said["times"])
    for ocean, draws in said["oceans"].items():
        print(ocean, [(o["bad"], o["good"], o["floats"]) for o in draws][:3])
        print("  chosen", [tuple(o["chosen"].values()) for o in draws])
        for key in draws[0]["found"]:
            print(
                "  ", key, [spread([o["found"][key][j] for o in draws]) for j in (0, 2)]
            )
        for k in ("one-class", "density"):
            print(
                "   chosen",
                k,
                [
                    spread([o["found"][f"{k} {o['chosen'][k]}"][j] for o in draws])
                    for j in (0, 2)
                ],
            )
        print(
            "   beyond",
            {
                length: spread([o["beyond"][length] for o in draws])
                for length in LENGTHS
            },
        )
        print(
            "   likely",
            {
                length: spread([o["likely"][length] for o in draws])
                for length in LENGTHS
            },
        )
        print(
            "   boundary",
            {
                k: spread([o["boundary"][k] for o in draws])
                for k in ("held", "good", "bad")
            },
        )
        print(
            "   pressure",
            {
                k: np.mean([o["by pressure"][k] for o in draws], 0).round(3)
                for k in draws[0]["by pressure"]
            },
        )
        print(
            "   profiles",
            {
                k: spread([o["profiles"][k] for o in draws])
                for k in draws[0]["profiles"]
            },
        )
        for j, share in enumerate(SHARES):
            print(
                "   planned",
                share,
                {
                    k: round(float(np.mean([o["planned"][j][k] for o in draws])), 3)
                    for k in ("old", "support", "held", "new")
                },
            )
    for share, draws in said["dirt"].items():
        print(
            "dirt",
            share,
            [tuple(o["chosen"].values()) for o in draws],
            "found",
            {
                k: spread([o["found"][f"{k} {o['chosen'][k]}"][2] for o in draws])
                for k in ("one-class", "density")
            },
            "ellipse",
            spread([o["found"]["ellipse"][2] for o in draws]),
            "at 0.4",
            spread([o["found"]["one-class 0.4"][2] for o in draws]),
            {
                k: spread([o["boundary"][k] for o in draws])
                for k in ("held", "good", "bad")
            },
        )
    print(round(said["seconds"], 1), "s")
