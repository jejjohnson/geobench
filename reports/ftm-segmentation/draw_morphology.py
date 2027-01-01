"""The figures of tutorial 17.5, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, packed, thin


FIGURES = {
    "stamp": "Shrink and grow, pixel by pixel",
    "blowout": "A huge plume, drawn in six ways",
    "small": "What cleaning does to small leaks",
}
WAYS = {
    "nothing": "the line alone",
    "open": "open",
    "close": "close",
    "open, then close": "open, then close",
    "close, then fill": "close, then fill holes",
}


if __name__ == "__main__":
    f = fit("morphology")
    draw(
        "morphology",
        "methane-morphology",
        FIGURES,
        dict(
            map=packed(f["map"], 10),
            masks=[
                dict(words=w, **thin({k: m[k] for k in ("pixels", "overlap", "long", "root", "mass")}, 4), mask=bits(m["mask"]), spine=bits(m["spine"]))
                for w, m in f["blowout"].items()
            ],
            small={s: [dict(words=w, **thin({k: f["ways"][f"{s}: {n}"][k] for k in ("half", "likely")}, 3)) for n, w in WAYS.items()] for s in ("raw", "calm")},
        ),
    )  # fmt: skip
