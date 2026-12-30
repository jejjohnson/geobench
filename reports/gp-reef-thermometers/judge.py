"""Thermometers by each rule, judged on the summers of 2011 to 2026, which no rule and no setting has seen.

Writes `fits/judged.json`. A reading is the satellite's temperature of the cell plus noise, whose part of each error is computed and not drawn.
"""

import json
from itertools import combinations

import numpy as np
from reef import CONFIG as REEF
from reef import (
    HERE,
    NOISE,
    covariance,
    doubt,
    farthest,
    for_cells,
    greedy,
    information,
    load,
    rest,
    variance,
    weights,
)
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
rms = lambda e: float(np.sqrt(np.mean(np.square(e))))


def settings(name="sea"):
    rows = json.loads((HERE / "fits/settings.json").read_text())[name]
    return next(row for row in rows if row["smoothness"] == REEF["smoothness"])


def judge(C, chosen, maps, reef):
    """Real error and promised one [degC], on the reef, in the whole sea, and for the mean of the reef; and how often the 90 % ranges hold on the reef.

    The noise of the thermometers isn't drawn: it adds a normal error of a known size to every map.
    """
    W = weights(C, chosen)
    off, shaky, sd = (
        maps[:, chosen] @ W.T - maps,
        NOISE * np.sqrt((W**2).sum(1)),
        np.sqrt(variance(C, chosen)),
    )
    real = lambda cells: float(
        np.sqrt((off[:, cells] ** 2).mean() + (shaky[cells] ** 2).mean())
    )
    mean = np.sqrt(
        (off[:, reef].mean(1) ** 2).mean() + NOISE**2 * (W[reef].mean(0) ** 2).sum()
    )
    a, b = ((sign * 1.6449 * sd[reef] - off[:, reef]) / shaky[reef] for sign in (1, -1))
    return dict(
        reef=real(reef),
        reef_said=rms(sd[reef]),
        sea=real(slice(None)),
        sea_said=rms(sd),
        mean=float(mean),
        inside=float((norm.cdf(a) - norm.cdf(b)).mean()),
    )


def every_set(C, reef, rng):
    """All sets of a few thermometers in a few cells: the information, and the variance that is left on the reef."""
    few = CONFIG["few"]
    cells = np.sort(rng.choice(len(C), few["cells"], replace=False))
    sets = np.array(list(combinations(range(few["cells"]), few["sensors"])))
    D, A = C[np.ix_(cells, cells)], C[np.ix_(cells, np.nonzero(reef)[0])]
    noisy = D[sets[:, :, None], sets[:, None, :]] + NOISE**2 * np.eye(few["sensors"])
    nats = 0.5 * np.linalg.slogdet(noisy / NOISE**2)[1]
    left = np.trace(C[np.ix_(reef, reef)]) - np.einsum(
        "sij,sij->s",
        np.linalg.inv(noisy),
        (A @ A.T)[sets[:, :, None], sets[:, None, :]],
    )
    left = np.sqrt(left / reef.sum())
    allowed = np.isin(np.arange(len(C)), cells)
    ours, reefs = (
        greedy(C, few["sensors"], doubt, allowed),
        greedy(C, few["sensors"], for_cells(reef), allowed),
    )
    histogram = lambda v: dict(
        zip(("count", "edge"), (a.tolist() for a in np.histogram(v, 60)), strict=True)
    )
    return dict(
        sets=len(sets),
        nats=dict(
            best=float(nats.max()),
            greedy=float(information(C, ours)),
            middle=float(np.median(nats)),
            better=int((nats > information(C, ours) + 1e-9).sum()),
            **histogram(nats),
        ),
        left=dict(
            best=float(left.min()),
            greedy=rms(np.sqrt(variance(C, reefs)[reef])),
            middle=float(np.median(left)),
            better=int((left < rms(np.sqrt(variance(C, reefs)[reef])) - 1e-9).sum()),
            **histogram(left),
        ),
    )


if __name__ == "__main__":
    sea, s, rng = load(), settings(), np.random.default_rng(CONFIG["seed"])
    x, reef, learned = sea["x"], sea["reef"], sea["learned"]
    maps, old, C = (
        sea["warmer"][~learned],
        sea["warmer"][learned],
        np.asarray(covariance(s, x)),
    )
    most, everything, counts = CONFIG["most"], np.ones(len(x), bool), CONFIG["counts"]
    rules = dict(
        doubt=greedy(C, most, doubt), rest=greedy(C, most, rest), sea=greedy(C, most, for_cells(everything)), reef=greedy(C, most, for_cells(reef)), on_reef=greedy(C, most, for_cells(reef), reef),
        far=farthest(x, most), maps=greedy(old.T @ old / len(old), most, for_cells(reef)),
    )  # fmt: skip
    curve = lambda chosen: [judge(C, chosen[:n], maps, reef) for n in counts]
    out = dict(
        counts=counts,
        cells=len(x),
        reefs=int(reef.sum()),
        maps=[len(old), len(maps)],
        places=rules,
        rules={k: curve(v) for k, v in rules.items()},
    )
    for name, among in dict(random=everything, random_reef=reef).items():
        sets = [
            rng.choice(np.nonzero(among)[0], most, replace=False).tolist()
            for _ in range(CONFIG["random"])
        ]
        out["rules"][name] = [
            [judge(C, chosen[:n], maps, reef)[k] for k in ("reef", "sea")]
            for chosen in sets
            for n in counts
        ]
        out["rules"][name] = np.reshape(
            out["rules"][name], (len(sets), len(counts), 2)
        ).tolist()
    # information, one thermometer after the other
    nats = lambda chosen: [
        float(information(C, chosen[:n])) for n in range(1, most + 1)
    ]
    sets = [
        rng.choice(len(x), most, replace=False).tolist()
        for _ in range(CONFIG["random"])
    ]
    out["nats"] = dict(
        greedy=nats(rules["doubt"]),
        random=np.median([nats(chosen) for chosen in sets], 0).tolist(),
    )
    # a design with the wrong length, used with the right one and with the wrong one
    out["wrong"] = []
    for times in CONFIG["wrong"]:
        W = np.asarray(covariance({**s, "length": times * s["length"]}, x))
        chosen = greedy(W, CONFIG["wrong_count"], for_cells(reef))
        out["wrong"].append(
            dict(
                times=times,
                right=judge(C, chosen, maps, reef),
                wrong=judge(W, chosen, maps, reef),
            )
        )
    out["every"] = every_set(C, reef, rng)
    (HERE / "fits/judged.json").write_text(json.dumps(out))
    for k, v in out["rules"].items():
        print(
            k,
            [round(r["reef"], 3) for r in v]
            if isinstance(v[0], dict)
            else np.median(v, 0)[:, 0].round(3).tolist(),
        )
