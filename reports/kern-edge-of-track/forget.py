"""The numbers of page 8.2: water vapour from four channels, with a price on the dependence of the predictions on the angle. Under a minute."""

import json
import time

import numpy as np
from track import HERE, by_angle, centred, cka, looks, standard, table

from geobench.tutorials.kernels import rbf
from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CHANNELS = [c - 1 for c in CONFIG["channels"]]
PRICES, LENGTH, RIDGE = CONFIG["prices"], CONFIG["length"], CONFIG["ridge"]


def whitened(old, new, floor=CONFIG["floor"]):
    """Both sets of rows on the principal components of the old one, each of about the same spread."""
    mean, sd = old.mean(0), old.std(0)
    values, V = np.linalg.eigh(np.cov(((old - mean) / sd).T))
    turn = V / np.sqrt(values + floor)
    return (old - mean) / sd @ turn, (new - mean) / sd @ turn


def penalty(s, length):
    """M = H K_s H / N², so that f' M f is the HSIC of f and the angle, with a product kernel on f."""
    return centred(table(s, length)) / len(s) ** 2


def forgetful(Z, y, M, prices, length=LENGTH, ridge=RIDGE):
    """The weights of the kernel ridge for each price: (K + λN I + μN M K) α = y − ȳ."""
    K, eye = rbf(Z, Z, length), np.eye(len(Z))
    return [
        np.linalg.solve(K + ridge * eye + price * len(Z) * M @ K, y - y.mean())
        for price in prices
    ]


def split(seed, learn=CONFIG["learn"], test=CONFIG["test"]):
    """Looks to learn from, others to choose the settings (both from the first half of the days), and a test from the later days."""
    d, rng = looks(), np.random.default_rng(seed)
    late = d["passage"] > d["passage"].max() // 2
    early = rng.choice(np.flatnonzero(~late), learn + CONFIG["held"], replace=False)
    return d, early[:learn], early[learn:], rng.choice(np.flatnonzero(late), test, replace=False)  # fmt: skip


def judged(guess, water, angle):
    """The error, the stripes in it (the spread of its mean over the track), and how strongly the predictions depend on the angle."""
    mean, _ = by_angle(guess - water, angle)
    level, spread = by_angle(guess, angle)
    few = slice(0, CONFIG["for_cka"])
    s = table(standard(angle[few]), CONFIG["cka_length"])
    return dict(
        error=rms(guess - water),
        stripes=float(mean.std()),
        mean=mean.tolist(),
        level=level.tolist(),
        spread=spread.tolist(),
        cka=float(cka(table(standard(guess[few]), CONFIG["cka_length"]), s)),
        line=float(cka(table(standard(guess[few]), "line"), s)),
    )


def one(seed, learn):
    """All ways to treat the angle, learned from the same looks."""
    d, a, held, test = split(seed, learn)
    X, y, s = d["heat"][:, CHANNELS], d["water"], standard(d["angle"])
    new = np.r_[held, test]
    Z, Znew = whitened(X[a], X[new])
    K, start = rbf(Znew, Z, LENGTH), y[a].mean()
    guesses = {
        f"price {price:g}": start + K @ w
        for price, w in zip(
            PRICES,
            forgetful(Z, y[a], penalty(s[a], CONFIG["angle_length"]), PRICES),
            strict=True,
        )
    }
    # tell it the angle: one more input
    width = CONFIG["angle_weight"]
    A, B = np.c_[Z, width * s[a]], np.c_[Znew, width * s[new]]
    w = forgetful(A, y[a], np.zeros((len(a), len(a))), [0])[0]
    guesses["angle as input"] = start + rbf(B, A, LENGTH) @ w
    # take the mean at each angle out of the channels first (a polynomial), which needs the angle too
    curve = np.polyfit(s[a], X[a], CONFIG["degree"])
    flat = lambda q: X[q] - np.stack([np.polyval(c, s[q]) for c in curve.T], axis=1)
    C, Cnew = whitened(flat(a), flat(new))
    w = forgetful(C, y[a], np.zeros((len(a), len(a))), [0])[0]
    guesses["angle taken out first"] = start + rbf(Cnew, C, LENGTH) @ w
    many = len(held)
    return dict(
        correlation=float(np.corrcoef(y[a], s[a])[0, 1]),
        held={
            k: judged(g[:many], y[held], d["angle"][held]) for k, g in guesses.items()
        },
        test={
            k: judged(g[many:], y[test], d["angle"][test]) for k, g in guesses.items()
        },
        truth=judged(y[test], y[test], d["angle"][test]),
    )


def few_passes(passage, seed=0):
    """Learn from a single pass, where weather and angle are linked by chance, or from the first six (`passage` is None), and predict the later days."""
    d, rng = looks(), np.random.default_rng([CONFIG["pass_seed"], 99 if passage is None else passage, seed])  # fmt: skip
    X, y, s = d["heat"][:, CHANNELS], d["water"], standard(d["angle"])
    half = d["passage"].max() // 2
    pool = d["passage"] <= half if passage is None else d["passage"] == passage
    a = rng.choice(np.flatnonzero(pool), CONFIG["single"], replace=False)
    late = np.flatnonzero(d["passage"] > half)
    test = rng.choice(late, CONFIG["test"], replace=False)
    Z, Znew = whitened(X[a], X[test])
    K, M = rbf(Znew, Z, LENGTH), penalty(s[a], CONFIG["angle_length"])
    return dict(
        link=float(
            cka(
                table(standard(y[a]), CONFIG["cka_length"]),
                table(s[a], CONFIG["cka_length"]),
            )
        ),
        error=[
            rms(y[a].mean() + K @ w - y[test]) for w in forgetful(Z, y[a], M, PRICES)
        ],
    )


def maps(shown=CONFIG["shown"]):
    """The water vapour of a pass that was not learned from, for each price of `mapped`."""
    d, rng = looks(), np.random.default_rng(CONFIG["seed"])
    with np.load(HERE / "data/track.npz") as whole:
        good = whole["shown_good"]
        new = whole["shown_heat"][good][:, CHANNELS] / 100.0
    X, y, s = d["heat"][:, CHANNELS], d["water"], standard(d["angle"])
    early = (d["passage"] <= d["passage"].max() // 2) & (d["passage"] != shown)
    a = rng.choice(np.flatnonzero(early), CONFIG["learn"], replace=False)
    Z, Znew = whitened(X[a], new)
    M = penalty(s[a], CONFIG["angle_length"])
    weights = forgetful(Z, y[a], M, CONFIG["mapped"])
    K = rbf(Znew, Z, LENGTH)
    return {
        f"{price:g}": np.round(y[a].mean() + K @ w, 2).tolist()
        for price, w in zip(CONFIG["mapped"], weights, strict=True)
    }


if __name__ == "__main__":
    began = time.perf_counter()
    seeds = range(CONFIG["draws"])
    said = dict(prices=PRICES, channels=CONFIG["channels"])
    said["draws"] = run_jobs(one, [(k, CONFIG["learn"]) for k in seeds])
    early = range(looks()["passage"].max() // 2 + 1)
    said["one pass"] = run_jobs(few_passes, [(p,) for p in early])
    said["six passes"] = run_jobs(few_passes, [(None, k) for k in early])
    said["maps"] = maps()
    # looks for the page's code: the first half to learn from, the others from later days
    d, a, _, test = split(0)
    rows = np.r_[a[: CONFIG["carried"]], test[: CONFIG["carried"]]]
    said["looks"] = dict(
        heat=d["heat"][rows][:, CHANNELS].T.tolist(),
        water=d["water"][rows].tolist(),
        angle=d["angle"][rows].tolist(),
    )
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/forget.json").write_text(json.dumps(said) + "\n")
    for part in ("held", "test"):
        print(part)
        for k in said["draws"][0][part]:
            row = [[g[part][k][q] for g in said["draws"]] for q in ("error", "stripes", "cka", "line")]  # fmt: skip
            print(f"  {k:24s}", *(f"{np.mean(v):.4f} [{np.min(v):.3f} {np.max(v):.3f}]" for v in row))  # fmt: skip
    for name in ("one pass", "six passes"):
        for g in said[name]:
            print(name, "link", round(g["link"], 3), np.round(g["error"], 2))
    print(
        "truth",
        {k: v for k, v in said["draws"][0]["truth"].items() if not isinstance(v, list)},
    )
    print(round(said["seconds"], 1), "s")
