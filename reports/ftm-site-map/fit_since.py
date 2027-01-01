"""The numbers of 23.3: when each pad came, and how well four ways to say so agree with
the eye: the difference of two yearly lists, a jump of the score at the same place, a
jump of its brightness, and a model with two states."""

import json
from itertools import pairwise

import numpy as np
from history import CONFIG as HISTORY, YEARS, asked, candidates, forward_backward, learn
from merging import HERE, METRE, middles, row_of, scenes_of, sites
from read_dates import CONFIG as DATES, piece
from scipy.spatial import cKDTree
from scipy.special import logit

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def listed(at):
    """Whether each place is in the list of each year, (place, year)."""
    out = []
    for year in YEARS:
        one = sites(scenes_of(year))
        kept = middles(one["boxes"])[one["days"] >= CONFIG["votes"]]
        out.append(cKDTree(kept).query(at)[0] * METRE < HISTORY["near"])
    return np.stack(out, 1)


def news(at, line):
    """How many finds of two years' lists in a row are only on the later one, over all
    years, and how many of these are at the places `at`."""
    lists = [middles(sites(scenes_of(y), line=line)["boxes"]) for y in YEARS]
    near, out = HISTORY["near"] / METRE, dict(all=0, here=0)
    for old, new in pairwise(lists):
        new = new[cKDTree(old).query(new)[0] >= near]
        out["all"] += len(new)
        out["here"] += int((cKDTree(at).query(new)[0] < near).sum())
    return out


def contrast(boxes):
    """How much brighter a box is than the ring around it in each year's middle picture,
    in ln of reflectance, (place, year). The saved shades are even in that ln."""
    top, left, *_ = piece(DATES["field"])
    low, high = DATES["shade"]["low"], DATES["shade"]["high"]
    wide, out = CONFIG["ring"], []
    with np.load(HERE / "years.npz") as file:
        for year in YEARS:
            light = file[year].mean(0) / 254 * np.log(high / low)
            row = []
            for a, b, c, d in np.round(boxes - [top, left, top, left]).astype(int):
                a_, b_ = max(a - wide, 0), max(b - wide, 0)
                near = light[a_ : c + wide, b_ : d + wide]
                inner = np.zeros(near.shape, bool)
                inner[max(a, 0) - a_ : c - a_, max(b, 0) - b_ : d - b_] = True
                row.append(np.median(near[inner]) - np.median(near[~inner]))
            out.append(row)
    return np.array(out).T


def eye():
    """The places that we looked at in nine pictures: what we saw, and when it came."""
    with open(HERE / "looked/years.json") as file:
        return json.load(file)


def judged(says, table, row, weight, key, rng):
    """Precision and recall of `says` (place, step between two years) against the eye.
    A step counts only in the right year. Every looked-at place stands for `weight`."""
    years = np.array([int(y) for y in YEARS[1:]])
    right, wrong, missed = np.zeros((3, len(table)))
    for k, one in enumerate(table):
        when, said = one.get(key), years[says[row[k]]]
        right[k] = when in said
        wrong[k] = len(said) - right[k]
        missed[k] = isinstance(when, int) and not right[k]

    def both(pick):
        r, w, m = ((weight * x)[pick].sum() for x in (right, wrong, missed))
        return r / (r + w) if r + w else np.nan, r / (r + m) if r + m else np.nan

    everyone = np.arange(len(table))
    draws = [both(rng.choice(everyone, len(table))) for _ in range(CONFIG["draws"])]
    low, high = np.nanquantile(draws, CONFIG["range"], 0)
    return {
        name: None if np.isnan(v) else dict(value=float(v), low=float(a), high=float(b))
        for name, v, a, b in zip(
            ("precision", "recall"), both(everyone), low, high, strict=True
        )
    } | dict(right=int(right.sum()), wrong=int(wrong.sum()), missed=int(missed.sum()))


def why(says, table, row):
    """The places that were called new in a wrong year: a pad all along, one that came
    in another year, or no pad at all."""
    years, out = np.array([int(y) for y in YEARS[1:]]), dict(always=0, other=0, none=0)
    for k, one in enumerate(table):
        when = one.get("since")
        wrong = int((years[says[row[k]]] != when).sum())
        out["none" if when is None else "always" if when == "before" else "other"] += (
            wrong
        )
    return out


if __name__ == "__main__":
    rng, c = np.random.default_rng(CONFIG["seed"]), CONFIG
    some = candidates()
    at = middles(some["boxes"])
    seen = asked(at).mean(2)
    law = learn(seen, HISTORY["turns"])
    pad, up, down, _ = forward_backward(seen, law)
    lists, light = listed(at), contrast(some["boxes"])
    rise, bright = np.diff(seen, axis=1), np.diff(light, axis=1)
    came = {"list": ~lists[:, :-1] & lists[:, 1:], "model": up > c["sure"]}
    went = {"list": lists[:, :-1] & ~lists[:, 1:], "model": down > c["sure"]}
    came |= {f"score {j}": rise > j for j in c["jumps"]}
    went |= {f"score {j}": rise < -j for j in c["jumps"]}
    came |= {f"light {j}": bright > j for j in c["steps"]}
    went |= {f"light {j}": bright < -j for j in c["steps"]}
    for j in c["lines"]:  # the same place in both years, with a line on its score
        on = seen > logit(j)
        came[f"place {j}"] = ~on[:, :-1] & on[:, 1:]
        went[f"place {j}"] = on[:, :-1] & ~on[:, 1:]

    table = [t for t in eye() if t["we"] != "unclear"]
    row = row_of([t["box"] for t in table], some["boxes"])
    moved = (up > c["sure"]).any(1) | (down > c["sure"]).any(1)
    group = np.where(
        moved,
        "moved",
        np.where((came["list"] | went["list"]).any(1), "flickered", "still"),
    )
    kind = np.array([t["group"] for t in table])
    if (group[row] != kind).any():
        raise ValueError("a place that we looked at is in another group now")
    weight = np.array([(group == k).sum() / (kind == k).sum() for k in kind])
    out = dict(
        law=law,
        places=len(at),
        groups={
            k: dict(places=int((group == k).sum()), looked=int((kind == k).sum()))
            for k in dict.fromkeys(kind)
        },
        pads=pad.sum(0).tolist(),
        new={k: came[k].sum(0).tolist() for k in ("list", "model")},
        gone={k: went[k].sum(0).tolist() for k in ("list", "model")},
        in_list=lists.sum(0).tolist(),
        judged=dict(
            new={
                k: judged(v, table, row, weight, "since", rng) for k, v in came.items()
            },
            gone={
                k: judged(v, table, row, weight, "gone", rng) for k, v in went.items()
            },
        ),
        news={j: news(at, j) for j in c["lines"]},
        false_news=why(came["list"], table, row),
        eye={k: sum(t["we"] == k for t in eye()) for k in ("pad", "none", "unclear")},
    )
    print({k: v for k, v in out.items() if k != "judged"})
    for what, ways in out["judged"].items():
        for k, v in ways.items():
            print(
                what,
                k,
                *(
                    f"{v[n]['value']:.2f} ({v[n]['low']:.2f}-{v[n]['high']:.2f})"
                    if v[n]
                    else "no calls"
                    for n in ("precision", "recall")
                ),
                v["right"],
                v["wrong"],
                v["missed"],
            )
    (HERE / "fits/since.json").write_text(json.dumps(out))
    np.savez_compressed(
        HERE / "fits/since.npz",
        boxes=some["boxes"],
        seen=seen,
        pad=pad,
        up=up,
        down=down,
        lists=lists,
        light=light,
    )
