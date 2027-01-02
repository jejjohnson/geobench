"""The numbers of tutorial 3.4: how plumes wave. What a mean of many pictures hides, and a
prior on the middle of a plume that is learned from pictures of satellites."""

import numpy as np
from grass import HERE, quantiles, save
from plumax.gauss_plume import CentrelinePrior
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BURST = read_settings(HERE / "make_blowout.py")
STEPS = np.arange(*read_settings(HERE / "fetch_landfills.py")["steps"])


# ---- pictures of one burst pipeline
def across(gas):
    """The gas, its middle and its width in every column of each picture."""
    y = (np.arange(gas.shape[1]) + 0.5 - BURST["source"][0]) * BURST["size"]
    mass = gas.sum(1)
    middle = np.einsum("pyx,y->px", gas, y) / mass
    wide = np.einsum("pyx,y->px", gas, y**2) / mass - middle**2
    return mass, middle, np.sqrt(wide)


def split(gas, x):
    """Var[y] = E[Var(y | picture)] + Var[E(y | picture)], every picture counting as much
    as it has gas: the width of the mean is the width of a picture and how far its middle
    goes."""
    mass, middle, wide = across(gas)
    share = mass / mass.sum(0)
    one = (share * wide**2).sum(0)
    centre = (share * middle).sum(0)
    sway = (share * (middle - centre) ** 2).sum(0)
    _, _, mean = across(gas.mean(0, keepdims=True))
    # a mean of a few pictures: how wide it is, over and over
    rng = np.random.default_rng(CONFIG["mean"]["seed"])
    few = {}
    for n in CONFIG["mean"]["pictures"]:
        pick = [
            rng.choice(len(gas), n, replace=False)
            for _ in range(CONFIG["mean"]["tries"])
        ]
        few[str(n)] = np.array(
            [across(gas[p].mean(0, keepdims=True))[2][0] for p in pick]
        )
    at = lambda v: np.interp(CONFIG["mean"]["at"], x, v)
    peak = gas.max(1)
    return dict(
        picture=np.sqrt(one),
        sway=np.sqrt(sway),
        mean=mean[0],
        few={
            n: [quantiles(c) for c in np.array([at(v) for v in few[n]]).T] for n in few
        },
        peak=dict(mean=gas.mean(0).max(0), picture=np.median(peak, 0)),
    )


# ---- the middle of a plume over its distance
def line_of(s, seen):
    """The line from the source to the middle of the gas that is seen."""
    gas, x = s["gas"] * seen, s["x"]
    return (gas @ s["y"]) / (gas @ x) * x


def waves(mass, middle, wide, x, rule):
    """One series a plume: from its source to the first step without enough gas, in metres
    off the line from the source to the middle of its gas."""
    out = []
    for k in range(len(middle)):
        y = middle[k]
        gone = np.flatnonzero(~np.isfinite(y))
        end = gone[0] if len(gone) else len(y)
        if end == 0 or x[end - 1] < rule["least"]:
            continue
        s = dict(x=x[:end], y=y[:end], wide=wide[k][:end], gas=mass[k][:end], who=k)
        out.append(s | dict(y=s["y"] - line_of(s, np.full(end, True))))
    return out


def covariance(x, kind, p):
    """C = A² + B² x xᵀ + K(x, x) + τ² I: the pin is off, the line is turned, the plume waves,
    and the middle of a step isn't known better than τ."""
    off, tau, amplitude, length = np.exp(p)
    c = off**2 + CONFIG["turn"] ** 2 * np.outer(x, x) + tau**2 * np.eye(len(x))
    if kind != "straight":
        c = c + np.asarray(CentrelinePrior(length, amplitude, kind)(x), float)
    return c


def surprise(series, kind, p):
    """−log p(y) of every plume, in nats. The factor of the first n steps is the corner of
    the factor of all of them, so one plume's is every plume's."""
    far = max(series, key=lambda s: len(s["x"]))["x"]
    low = np.linalg.cholesky(covariance(far, kind, p))
    count = np.array([len(s["x"]) for s in series])
    there = np.arange(len(far)) < count[:, None]
    y = np.zeros(there.shape)
    y[there] = np.concatenate([s["y"] for s in series])
    half = solve_triangular(low, y.T, lower=True).T * there
    size = (np.log(np.diag(low)) * there).sum(1)
    return 0.5 * (half**2).sum(1) + size + count / 2 * np.log(2 * np.pi)


def learn(series, kind):
    start = np.log(CONFIG["start"])
    free = 2 if kind == "straight" else 4

    def miss(q):
        p = np.concatenate([q, start[free:]])
        return surprise(series, kind, p).mean() if np.all(np.abs(p) < 12) else 1e9

    best = minimize(miss, start[:free], method="Nelder-Mead", options=CONFIG["search"])
    return np.concatenate([best.x, start[free:]])


def hidden(s, where):
    """Which steps of a plume are covered."""
    share = np.arange(len(s["x"])) / len(s["x"])
    low, high = CONFIG["hide"][where]
    return (share >= low) & (share < high)


def guess(s, kind, p, gone):
    """Where the covered part of a plume goes, from the part that is seen, and how sure
    that is."""
    c = covariance(s["x"], kind, p)
    # the line of the plume, from the seen part alone
    line = line_of(s, ~gone)
    gain = np.linalg.solve(c[np.ix_(~gone, ~gone)], c[np.ix_(~gone, gone)])
    left = np.diag(c)[gone] - (c[np.ix_(gone, ~gone)] * gain.T).sum(1)
    return line[gone] + gain.T @ (s["y"] - line)[~gone], np.sqrt(left)


def ruled(series, where):
    """The same test for a ruler: join the two edges of a gap, and at the far end go on
    beside the line of the seen part. Nothing is learned, and there is no bar."""
    miss = []
    for s in series:
        gone = hidden(s, where)
        line = line_of(s, ~gone)  # the line of the plume, from the seen part alone
        bend = np.interp(s["x"][gone], s["x"][~gone], (s["y"] - line)[~gone])
        says = line[gone] + bend
        miss.append(np.sqrt(np.mean((s["y"][gone] - says) ** 2)))
    return dict(miss=quantiles(miss))


def judge(train, test):
    """Learn each prior on one half of the plumes, and try it on the other half."""
    out = {}
    for kind in CONFIG["kinds"]:
        p = learn(train, kind)
        tried = {}
        for where in ("end", "gap"):
            miss, held = [], []
            for s in test:
                gone = hidden(s, where)
                says, bar = guess(s, kind, p, gone)
                off = np.abs(s["y"][gone] - says)
                miss.append(np.sqrt(np.mean(off**2)))
                held.append(np.mean(off < CONFIG["hide"]["bar"] * bar))
            tried[where] = dict(miss=quantiles(miss), held=float(np.mean(held)))
        named = dict(zip(("off", "tau", "amplitude", "length"), np.exp(p), strict=True))
        out[kind] = named | tried | dict(nats=surprise(test, kind, p), settings=p)
    return out


def straightened(series):
    """How much wider a plume is around the best straight line than around its own middle,
    and how far its middle goes from that line."""
    more, sway = [], []
    for s in series:
        line = np.polyval(np.polyfit(s["x"], s["y"], 1, w=np.sqrt(s["gas"])), s["x"])
        gap = np.average((s["y"] - line) ** 2, weights=s["gas"])
        own = np.average(s["wide"] ** 2, weights=s["gas"])
        more.append(np.sqrt(1 + gap / own))
        sway.append(np.sqrt(gap))
    return dict(more=quantiles(more), sway=quantiles(sway))


def told(series, learned, picks):
    """For a few plumes: what was seen, what was covered, and what each prior says."""
    out = []
    for k in picks:
        s = series[k]
        row = dict(x=s["x"], y=s["y"], wide=s["wide"])
        for where in ("end", "gap"):
            gone = hidden(s, where)
            row[where] = dict(gone=gone)
            for kind, q in learned.items():
                says, bar = guess(s, kind, q["settings"], gone)
                row[where][kind] = dict(says=says, bar=CONFIG["hide"]["bar"] * bar)
        out.append(row)
    return out


def kept(learned):
    base = learned["straight"]["nats"]
    return {
        k: {n: v for n, v in q.items() if n not in ("nats", "settings")}
        | dict(
            gain=float((q["nats"] - base).mean() * -1),
            better=float(np.mean(q["nats"] < base)),
        )
        for k, q in learned.items()
    }


if __name__ == "__main__":
    gas = np.load(HERE / "fits/blowout.npz")["gas"]
    size, start = BURST["size"], int(BURST["source"][1])
    gas = gas[:, :, start + 1 :]
    x = (np.arange(gas.shape[2]) + 1.5) * size  # the middles of the pixels
    burst = split(gas, x)
    mass, centre, wide = across(gas)
    every = CONFIG["burst"]["every"]
    world = waves(
        mass[:, ::every],
        centre[:, ::every],
        wide[:, ::every],
        x[::every],
        CONFIG["real"],
    )

    d = np.load(HERE / "data/landfills.npz")
    middle = (STEPS[:-1] + STEPS[1:]) / 2
    use, one = middle > 0, d["pins"] == 1
    part = lambda name: d[name][one][:, use]
    real = waves(part("gas"), part("middle"), part("wide"), middle[use], CONFIG["real"])
    site = d["site"][one]
    # the plumes of a landfill are all in one half
    even = np.array([site[s["who"]] % 2 == 0 for s in real])
    half = [
        [s for s, e in zip(real, even, strict=True) if e == w] for w in (True, False)
    ]
    learned = judge(*half)
    again = judge(*half[::-1])
    other = judge(world[::2], world[1::2])
    for name, q in dict(real=learned, again=again, burst=other).items():
        print(name, kept(q))
    shown = CONFIG["burst"]["shown"]
    row = slice(*CONFIG["burst"]["rows"])
    at = {n: gas[:n].mean(0) for n in CONFIG["burst"]["means"]}
    save(
        "axis",
        dict(
            x=x,
            burst=burst,
            size=size,
            rows=[BURST["source"][0] - row.start, size],
            pictures=np.rint(gas[:shown, row] * CONFIG["ppm_m"]).astype(int),
            middles=centre[:shown],
            wides=wide[:shown],
            means={
                str(n): np.rint(v[row] * CONFIG["ppm_m"]).astype(int)
                for n, v in at.items()
            },
            count=len(gas),
            real=dict(
                ruler={w: ruled(half[1], w) for w in ("gap", "end")},
                ruler_again={w: ruled(half[0], w) for w in ("gap", "end")},
                count=len(real),
                sites=len({int(site[s["who"]]) for s in real}),
                long=quantiles([s["x"][-1] for s in real]),
                halves=[len(h) for h in half],
                learned=kept(learned),
                again=kept(again),
                straightened=straightened(real),
                told=told(half[1], learned, CONFIG["told"]),
            ),
            world=dict(
                count=len(world),
                ruler={w: ruled(world[1::2], w) for w in ("gap", "end")},
                learned=kept(other),
                straightened=straightened(world),
            ),
        ),
    )
    print(
        burst["picture"][[16, 33, 66, 132]],
        burst["sway"][[16, 33, 66, 132]],
        burst["mean"][[16, 33, 66, 132]],
    )
    print({n: np.round(v, 0).tolist() for n, v in burst["few"].items()})
    print(len(real), straightened(real), straightened(world))
