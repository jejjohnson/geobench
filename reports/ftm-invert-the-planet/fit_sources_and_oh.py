"""The numbers of tutorial 33.4: more gas out, or less gas burned? Writes
`fits/sources_and_oh.json`."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from fit_regions import rms
from inverse import invert, prior, responses, unknowns, yearly
from run_responses import CONFIG as RUNS
from trust import real
from truth import known_world
from world import (
    AREA,
    DAYS,
    HERE,
    PPB,
    REGIONS,
    ROWS,
    TG,
    load,
    losses,
    regions,
    save,
    weather,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OLD = HERE.parent / "ftm-around-the-planet"


def burned():
    """What OH takes in each belt and season   [Tg in a year], as the runs have them."""
    run = np.load(OLD / "fits/whole.npz")
    mass = load().mass[:-1]
    monthly = np.stack([m.mean(0) for m in np.split(mass, np.cumsum(DAYS)[:-1])])
    lost = losses(*weather())[0] * run["means"][:, 0] * monthly / PPB / TG
    lost = (lost * (DAYS * 86400)[:, None, None, None]).sum((1, 3))  # (month, row)
    walls = RUNS["fire"]
    belts = [(a <= ROWS) & (b > ROWS) for a, b in pairwise(walls)]
    return np.array(
        [[lost[list(s)][:, b].sum() for s in RUNS["seasons"]] for b in belts]
    )


def with_oh(runs, p, shared=None):
    """The problem with sixteen more unknowns: by how many per cent OH is weaker in each
    belt and season."""
    shared = CONFIG["shared"] if shared is None else shared
    which = [n for n, name in enumerate(runs["names"]) if name.startswith("oh")]
    add = np.concatenate([runs["others_low"][which], runs["others_flasks"][which]], 1).T
    add = add / (100 * RUNS["weaker"])  # for one per cent
    add = add[seen(runs, p)]
    size, extra = p.h.shape[1], len(which)
    b = np.zeros((size + extra,) * 2)
    b[:size, :size] = p.b
    own = CONFIG["own"] * min(shared / CONFIG["shared"], 1)
    b[size:, size:] = shared**2 + own**2 * np.eye(extra)
    return replace(p, h=np.hstack([p.h, add]), b=b)


def seen(runs, p):
    """Which of all readings are in the problem."""
    keys = runs["keys"] % 3312 // 72
    sat = np.isin(keys, np.unique(p.site[p.sat].astype(int) // 72)) & p.sat.any()
    flasks = np.isin(np.load(HERE / "fits/eyes.npz")["flask_site"], p.site[~p.sat])
    return np.concatenate([sat, flasks])


def two(p, q, cov, share):
    """The sum of all sources [Tg] and the strength of OH [% weaker, weighted with what
    it takes]: their values and covariance."""
    a = np.zeros((2, len(q)))
    a[0] = yearly(p).sum(0)
    a[1, -len(share) :] = share
    return dict(at=a @ q, cov=a @ cov @ a.T)


def main():
    runs, out = responses(), {}
    p = real(runs)
    taken = burned()
    share = taken.ravel() / taken.sum()
    jobs, n = unknowns(), len(unknowns()) * 12
    out["burned"], out["map"] = taken, regions()
    out["sources"] = [[k, REGIONS[i]] for k, i in jobs]
    base = prior().sum()
    out["prior"] = base
    wide = with_oh(runs, p)
    weak = np.zeros(wide.h.shape[1])
    weak[-16:] = CONFIG["weaker"]
    signal = wide.h @ weak

    # the same readings from sources alone
    twin = replace(p, y=signal)
    tq, _ = invert(twin)
    left = signal - p.h @ tq
    plain = p.h[:, :n] @ tq[:n]
    which = [k for k, name in enumerate(runs["names"]) if name.startswith("oh")]
    column = runs["others_column"][which].sum(0) * CONFIG["weaker"] / 10
    other = np.einsum("u,umrc->mrc", tq[:n], runs["column"])
    size = column.shape[1:]
    zonal = lambda f: f.mean(-1)
    out["twins"] = dict(
        gas=float(tq[:n].sum()),
        less=float(taken.sum() * CONFIG["weaker"] / 100),
        signal=dict(sat=rms(signal[p.sat]), flasks=rms(signal[~p.sat])),
        left=dict(sat=rms(left[p.sat]), flasks=rms(left[~p.sat])),
        plain=dict(sat=rms(plain[p.sat]), flasks=rms(plain[~p.sat])),
        by_source=yearly(p) @ tq,
        others=tq[n:],
        oh=column,
        sources=other,
        belts=dict(oh=zonal(column), sources=zonal(other), lat=ROWS),
        burden=dict(
            oh=runs["others_burden"][which].sum(0) * CONFIG["weaker"] / 10,
            sources=tq[:n] @ runs["burden"],
        ),
        size=size,
        globe=dict(
            oh=(column * AREA).sum((1, 2)) / AREA.sum(),
            sources=(other * AREA).sum((1, 2)) / AREA.sum(),
        ),
    )

    # the ridge, for each pair of eyes
    w = known_world(runs, p)
    made = w["y"] + signal
    truth = w["q"].sum()
    out["ridge"] = {
        "prior": dict(at=[0, 0], cov=two(wide, 0 * weak, wide.b, share)["cov"])
    }
    for name, mine in dict(sat=p.sat, flasks=~p.sat, both=p.sat | True).items():
        few = wide.take(mine)
        out["ridge"][name] = two(few, *invert(few), share)
        few = replace(few, y=made[mine])
        out["ridge"][name]["made"] = two(few, *invert(few), share)["at"]
    out["truth"] = [truth, CONFIG["weaker"]]

    # a world with weaker OH, and two ways to read it
    a, before = yearly(p), prior().sum(1)
    short = replace(p, y=made)
    fixed, fcov = invert(short)
    free, cov = invert(replace(wide, y=made))
    aw = yearly(wide)
    sd = lambda a, c: np.sqrt(np.einsum("ij,jk,ik->i", a, c, a))
    out["known"] = dict(
        truth=before + w["q"].sum(1),
        fixed=before + a @ fixed,
        fixed_sd=sd(a, fcov),
        free=before + aw @ free,
        free_sd=sd(aw, cov),
        total=dict(
            fixed=base + a.sum(0) @ fixed,
            fixed_sd=sd(a.sum(0)[None], fcov)[0],
            free=base + aw.sum(0) @ free,
            free_sd=sd(aw.sum(0)[None], cov)[0],
        ),
    )
    # the real year
    fixed, fcov = invert(p)
    free, cov = invert(wide)
    out["real"] = dict(
        fixed=before + a @ fixed,
        fixed_sd=sd(a, fcov),
        free=before + aw @ free,
        free_sd=sd(aw, cov),
        oh=free[-16:].reshape(4, 4),
        oh_sd=np.sqrt(np.diag(cov))[-16:].reshape(4, 4),
        misses=dict(
            fixed=dict(
                sat=rms((p.y - p.h @ fixed)[p.sat]),
                flasks=rms((p.y - p.h @ fixed)[~p.sat]),
            ),
            free=dict(
                sat=rms((p.y - wide.h @ free)[p.sat]),
                flasks=rms((p.y - wide.h @ free)[~p.sat]),
            ),
        ),
    )
    cost = lambda q_, p_: float(
        np.sum((p_.y - p_.h @ q_) ** 2 / p_.r) + q_ @ np.linalg.solve(p_.b, q_)
    )
    out["real"]["cost"] = dict(fixed=cost(fixed, p), free=cost(free, wide))

    # how well would another gas have to know OH?
    out["knob"] = []
    for shared in CONFIG["tries"]:
        t = with_oh(runs, p, shared)
        q, cov = invert(t)
        r = two(t, q, cov, share)
        t2 = replace(t, y=made)
        q2, _ = invert(t2)
        out["knob"].append(
            dict(
                shared=shared,
                before=two(t, q, t.b, share)["cov"],
                real=r["at"],
                cov=r["cov"],
                made=two(t2, q2, cov, share)["at"],
                sources=before + aw @ q,
                sd=sd(aw, cov),
            )
        )

    # what can't be seen: directions in the sources of the year
    root = np.linalg.cholesky(wide.b + 1e-9 * np.eye(len(wide.b)))
    seen_by = root.T @ (wide.h.T / wide.r @ wide.h) @ root
    value = np.linalg.eigvalsh(seen_by)[::-1]
    out["directions"] = dict(
        strength=value,
        seen=int((value > 1).sum()),
        freedom=float((value / (1 + value)).sum()),
    )
    _, cov = invert(wide)
    add = np.zeros((1, len(cov)))
    add[0, -16:] = share * taken.sum() / 100
    a2 = np.vstack([aw, add])  # the sources of the year, and what OH leaves   [Tg]
    after, vector = np.linalg.eigh(a2 @ cov @ a2.T)
    vector = vector[:, ::-1] * np.sign(vector[-1, ::-1])  # the widest first
    out["directions"] |= dict(
        after=np.sqrt(after[::-1]),
        before=np.sqrt(np.einsum("ik,ij,jk->k", vector, a2 @ wide.b @ a2.T, vector)),
        moves=(vector * np.sqrt(after[::-1])).T,
    )
    save("sources_and_oh", out)
    return out


if __name__ == "__main__":
    print(f"wrote {HERE / 'fits/sources_and_oh.json'}: {len(main())} parts")
