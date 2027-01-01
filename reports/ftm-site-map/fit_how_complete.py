"""The numbers of 23.2: what a detector's finds are worth when sites are rare, how many
pads no list has, and a score that means what it says."""

import json
from itertools import combinations, product

import numpy as np
from fields import Field
from fit_where import part
from lists import CONFIG as LISTS, NAMES, experts, looked, paired, three, together
from merging import HERE, METRE, row_of, scenes_of, sites
from read_dates import CONFIG as DATES
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import chi2
from scores import inside, matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def precision(prior, found, false):
    """The share of finds that are real: `prior` the share of tiles with a site, `found`
    the share of those that are found, `false` the share of empty tiles that are."""
    right = prior * found
    return right / (right + (1 - prior) * false)


def side(boxes):
    """The side of a square as large as each box (m)."""
    return METRE * np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], 1))


def tiles(boxes, place, wide):
    """Which tiles of a piece of ground hold the middle of a box."""
    top, left, bottom, right = place
    at = ((boxes[:, :2] + boxes[:, 2:]) / 2 - [top, left]) // wide
    out = np.zeros(((bottom - top) // wide, (right - left) // wide), bool)
    ok = (at >= 0).all(1) & (at < out.shape).all(1)
    out[tuple(at[ok].astype(int).T)] = True
    return out


def rates(pads, boxes, scores):
    """The formula against the ground. The detector's two rates come from the practice
    ground. Then the test ground is cut in squares, sorted from few sites to many."""
    c = CONFIG
    found = boxes[scores >= LISTS["line"]]
    truth, said = (tiles(x, part("practice"), c["tile"]) for x in (pads, found))
    yes, no = said[truth].mean(), said[~truth].mean()
    truth, said = (tiles(x, part("test"), c["tile"]) for x in (pads, found))
    n = c["square"] // c["tile"]
    cut = lambda x: (
        x[: len(x) // n * n, : x.shape[1] // n * n]
        .reshape(len(x) // n, n, -1, n)
        .swapaxes(1, 2)
        .reshape(-1, n * n)
    )
    truth, said = cut(truth), cut(said)
    groups = []
    for some in np.array_split(np.argsort(truth.sum(1), kind="stable"), c["groups"]):
        t, s = truth[some], said[some]
        prior = t.mean()
        groups.append(
            dict(
                tiles=t.size,
                sites=int(t.sum()),
                finds=int(s.sum()),
                right=int((t & s).sum()),
                prior=float(prior),
                seen=float((t & s).sum() / max(s.sum(), 1)),
                formula=float(precision(prior, yes, no)),
            )
        )
    return dict(found=float(yes), false=float(no), groups=groups)


def capture(cells):
    """How many there are in all, from how many each pattern of lists has: for each pair
    of lists (Lincoln and Petersen), and for all three when any pair may depend on each
    other. `cells` maps a pattern such as (1, 0, 1) to a number."""
    add = lambda test: sum(n for has, n in cells.items() if test(has))
    out = {}
    for i, j in combinations(range(3), 2):
        one, two, both = (
            add(lambda h, which=which: all(h[k] for k in which))
            for which in ((i,), (j,), (i, j))
        )
        out[f"{NAMES[i]} and {NAMES[j]}"] = one * two / both if both else np.nan
    odd = cells[1, 1, 1] * cells[1, 0, 0] * cells[0, 1, 0] * cells[0, 0, 1]
    even = cells[1, 1, 0] * cells[1, 0, 1] * cells[0, 1, 1]
    out["all three"] = add(any) + (odd / even if even else np.nan)
    return out


def real(has, boxes, rng):
    """Of each pattern of lists, how many places are pads, from the ones we looked at;
    then the estimates, with ranges from drawing the looked-at places again."""
    eye, we = looked()
    row = row_of(eye, boxes)
    patterns = [p for p in product((0, 1), repeat=3) if any(p)]
    all_ = {p: int((has == p).all(1).sum()) for p in patterns}
    sure = {p: we[(has[row] == p).all(1)] for p in patterns}

    def estimate(draw):
        share = {p: draw(we_) for p, we_ in sure.items()}
        cells = {p: all_[p] * share[p] for p in patterns}
        return cells, dict(capture(cells), listed=sum(cells.values()))

    pads = lambda x: (x == "pad").sum() / max((x != "unclear").sum(), 1)
    cells, best = estimate(pads)
    draws = [
        estimate(lambda x: pads(rng.choice(x, len(x))))[1]
        for _ in range(CONFIG["draws"])
    ]
    raw = capture(all_)
    listed = {  # if none of the unclear places is a pad, or if all are
        k: sum(all_[p] * np.isin(we_, good).mean() for p, we_ in sure.items())
        for k, good in (("none", ["pad"]), ("all", ["pad", "unclear"]))
    }
    low, high = (
        {k: np.nanquantile([d[k] for d in draws], q) for k in best}
        for q in CONFIG["range"]
    )
    return dict(
        unclear=listed,
        patterns=[
            dict(
                has=list(p),
                places=all_[p],
                **{k: int((sure[p] == k).sum()) for k in ("pad", "none", "unclear")},
                real=cells[p],
                side=float(np.median(side(boxes[(has == p).all(1)]))),
            )
            for p in patterns
        ],
        estimates={
            k: dict(
                real=best[k],
                low=low[k],
                high=high[k],
                raw=raw.get(k, sum(all_.values())),
            )
            for k in best
        },
    )


def squares():
    """Random squares searched for pads that no list has: the count, and the number on
    the whole ground, with the range of a Poisson count."""
    with open(HERE / "looked/squares.json") as file:
        table = json.load(file)
    top, left, bottom, right = part("test")
    seen = sum(len(x) for x in table["missed"].values())
    unclear = sum(table["unclear"].values())
    squares_ = len(table["corners"])
    scale = (bottom - top) * (right - left) / CONFIG["searched"] ** 2 / squares_
    tail = CONFIG["range"]
    ends = chi2.ppf(tail[0], 2 * seen) / 2, chi2.ppf(tail[1], 2 * seen + 2) / 2
    return dict(
        squares=squares_,
        seen=seen,
        unclear=unclear,
        missed=seen * scale,
        low=ends[0] * scale,
        high=ends[1] * scale,
        with_unclear=(seen + unclear) * scale,
    )


def drawn():
    """Where experts drew every pad in a picture, three regions: how many the map and
    the network have, and how many neither has, against two lists that know nothing of
    each other."""
    out = {}
    for name in CONFIG["regions"]:
        e = experts(name)
        pads = [p for picture in e["pictures"] for p in picture["pads"]]
        pads = np.array(pads, float)
        alone = []  # two pictures can show the same pad: keep it once
        for k in range(len(pads)):
            if not len(alone) or matched(pads[[k]], pads[alone])[0] < 0:
                alone.append(k)
        pads = pads[alone]
        a, b = (
            np.isin(np.arange(len(pads)), covered(pads, x))
            for x in (Field(name).boxes, np.array(e["found"])[:, :4])
        )
        n, both = len(pads), int((a & b).sum())
        out[name] = dict(
            pads=n,
            both=both,
            only_map=int((a & ~b).sum()),
            only_theirs=int((~a & b).sum()),
            neither=int((~a & ~b).sum()),
            if_apart=float((1 - a.mean()) * (1 - b.mean()) * n),
            total=float(a.sum() * b.sum() / both),
            side_neither=float(np.median(side(pads[~a & ~b])))
            if (~a & ~b).any()
            else None,
            side_both=float(np.median(side(pads[a & b]))),
        )
    return out


def covered(pads, boxes):
    """The pads of which a list's box covers enough, whatever else it covers."""
    low = np.maximum(pads[:, None, :2], boxes[None, :, :2])
    high = np.minimum(pads[:, None, 2:], boxes[None, :, 2:])
    part_ = np.prod(np.clip(high - low, 0, None), -1)
    return np.flatnonzero(
        part_.max(1) >= CONFIG["covered"] * np.prod(pads[:, 2:] - pads[:, :2], 1)
    )


def fitted(x, hit):
    """a + b x, whose logistic is the chance of a hit: the most likely a and b."""
    loss = lambda q: np.logaddexp(0, -(2 * hit - 1) * (q[0] + q[1] * x)).mean()
    return minimize(loss, [0.0, 1.0]).x


def chance_of(scores, law):
    """The corrected score: the chance that a find is on the map."""
    return expit(law[0] + law[1] * logit(np.clip(scores, *CONFIG["sure"])))


def calibrated(pads, boxes, scores):
    """Does a score of 0.8 mean eight in ten? The score as it is, the same chance for
    every find, and a logistic curve fitted on the practice ground; all judged on the
    test ground, where a find is right if it is on the map."""
    c, place = CONFIG, {p: part(p) for p in ("practice", "test")}
    x, hit = {}, {}
    for p, ground in place.items():
        keep = inside(boxes, *ground) & (scores >= LISTS["lowest"])
        x[p] = scores[keep]
        hit[p] = matched(boxes[keep], pads[inside(pads, *ground)]) >= 0
    law = fitted(logit(np.clip(x["practice"], *c["sure"])), hit["practice"])
    ways = dict(
        raw=x["test"],
        constant=np.full(len(x["test"]), hit["practice"].mean()),
        fitted=chance_of(x["test"], law),
    )
    out, t = {}, hit["test"]
    for name, chance in ways.items():
        q = np.clip(chance, *c["sure"])
        which = np.minimum((chance * c["bins"]).astype(int), c["bins"] - 1)
        bins = [
            dict(
                said=float(chance[k].mean()), was=float(t[k].mean()), finds=int(k.sum())
            )
            for k in (which == b for b in range(c["bins"]))
            if k.any()
        ]
        out[name] = dict(
            brier=float(((chance - t) ** 2).mean()),
            log_loss=float(-np.where(t, np.log(q), np.log(1 - q)).mean()),
            expected=float(chance.sum()),
            bins=bins,
        )
    return dict(law=law.tolist(), finds=len(t), right=int(t.sum()), ways=out)


def by_eye(boxes, scores, has, places, law):
    """The same question to the eye: of the finds that we looked at, the share that are
    pads, for low and high scores. Each counts for the places that it stands for. The
    unclear ones are left out of `pads`, and count as none in `low` and as pads in
    `high`."""
    eye, we = looked()
    row = row_of(eye, places)
    use = has[row, 1]
    code = has @ [4, 2, 1]
    weight = np.bincount(code, minlength=8) / np.maximum(
        np.bincount(code[row[use]], minlength=8), 1
    )
    at = paired(eye[use], boxes)
    ok = at >= 0
    s, saw, w = scores[at[ok]], we[use][ok], weight[code[row[use]]][ok]
    out = []
    for k in np.array_split(np.argsort(s, kind="stable"), CONFIG["eye_bins"]):
        share = lambda good, v=saw[k], w=w[k]: float(np.average(v == good, weights=w))
        pad, unclear = share("pad"), share("unclear")
        out.append(
            dict(
                places=len(k),
                unclear=int((saw[k] == "unclear").sum()),
                score=float(np.average(s[k], weights=w[k])),
                map_says=float(np.average(chance_of(s[k], law), weights=w[k])),
                pads=pad / (1 - unclear),
                low=pad,
                high=pad + unclear,
            )
        )
    return out


if __name__ == "__main__":
    field, rng = Field(DATES["field"]), np.random.default_rng(CONFIG["seed"])
    ours = sites(scenes_of(LISTS["year"]), line=LISTS["lowest"])
    lists = three()
    places, has = together(lists)
    score = calibrated(field.boxes, ours["boxes"], ours["score"])
    out = dict(
        rates=rates(field.boxes, ours["boxes"], ours["score"]),
        lists={k: len(v) for k, v in lists.items()},
        real=real(has.astype(int), places, rng),
        squares=squares(),
        drawn=drawn(),
        score=score,
        by_eye=by_eye(ours["boxes"], ours["score"], has, places, score["law"]),
    )
    for k, v in out.items():
        print(k, json.dumps(v)[:2500])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/how_complete.json").write_text(json.dumps(out))
