"""The figures of tutorial 17.11, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, leak, np, thin


FIGURES = {
    "moved": "The right mask, a little to the side",
    "rims": "A pixel costs a small plume more",
    "pieces": "Which pieces count as a find?",
    "order": "Who wins depends on the question",
    "gas": "A good overlap and the right gas",
}
WAYS = {
    "one line, no blur": "one line, no blur",
    "blur, one line": "a blur, one line",
    "blur, two lines": "a blur, two lines",
    "total variation, two lines": "total variation, two lines",
    "network": "the network",
}


def runs(names):
    """A map of whole numbers, mostly zeros, as runs: a number and how often it follows."""
    flat = np.ravel(names).astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(flat)) + 1]
    return np.stack([flat[starts], np.diff(np.r_[starts, flat.size])], 1).ravel().tolist()


if __name__ == "__main__":
    f = fit("score_masks")
    rows, d = f["rows"], f["dots"]
    rng = np.random.default_rng(0)
    some = np.sort(rng.choice(len(d["size"]), min(400, len(d["size"])), False))
    draw(
        "score_masks",
        "methane-score-masks",
        FIGURES,
        dict(
            leaks=[leak(n) for n in ("straight", "split")],
            rims=thin(f["shifts"], 3),
            scene={k: dict(rows=len(s["truth"]), columns=len(s["truth"][0]), truth=runs(s["truth"]), ways=[dict(words=w, drawn=runs(s[n]), pairs=thin(s["pairs"][n], 3)) for n, w in WAYS.items()]) for k, s in f["shown"].items()},
            order=[
                dict(words=w, half=rows[n]["half"], likely=rows[n]["likely"], pixels=rows[n]["all_pixels"], leaks=float(np.mean(rows[n]["all"])),
                     f1={m: v["f1"] for m, v in rows[n]["whole"].items()}, panoptic={m: v["panoptic"] for m, v in rows[n]["whole"].items()},
                     mass=rows[n]["same_off"][4])
                for n, w in WAYS.items()
            ],
            dots=dict(size=[d["size"][i] for i in some], overlap=[d["overlap"][i] for i in some], mass=[d["mass"][i] for i in some]),
        ),
    )  # fmt: skip
