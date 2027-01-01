"""The figures of tutorial 18.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import bits, draw, fit, packed, photo

from geobench.tutorials.digits import thin


FIGURES = {
    "choose": "The seeds and the pool of one plume",
    "bias": "The strongest pixels are partly luck",
    "known": "What comes back of gas that we know",
}
WORDS = {
    "seeds 5 0": "5 seeds, not grown",
    "seeds 5 1": "5 seeds, grown by one pixel",
    "seeds 40 0": "40 seeds, not grown",
    "seeds 40 1": "40 seeds, grown by one pixel",
    "seeds 160 1": "every pixel of the candidate",
    "calm 100000.0": "40, grown, and no limit for the pool",
    "box 15": "40, grown, and a pool of 15 pixels around",
    "careless": "40, grown, and no limit, other plumes not kept out",
}


if __name__ == "__main__":
    f = fit("seeds")
    view = f["view"]
    counts = sorted({int(k.split()[1]) for k in f["empty"]})
    grown = sorted({int(k.split()[2]) for k in f["empty"]})
    known = []
    for name, words in WORDS.items():
        seeds = name.split()[1:] if name.startswith("seeds") else ["40", "1"]
        pairs = [
            (r[name][0], r["truth"][" ".join(seeds)]) for r in f["known"] if r[name]
        ]
        ratio = np.array([a / b for a, b in pairs])
        known.append(
            dict(
                words=words,
                half=thin(float(np.median(ratio))),
                likely=thin(np.quantile(ratio, [0.1, 0.9]).tolist()),
                count=len(ratio),
                truth=thin(float(np.median([b for _, b in pairs]))),
            )
        )
    draw(
        "seeds",
        FIGURES,
        dict(
            plume=f["plume"],
            pixels=f["pixels"],
            counts=counts,
            grown=grown,
            map=packed(view["map"], 1),
            ground=photo(view["light"]),
            outline=bits(view["outline"]),
            taken=bits(view["taken"]),
            pools={n: bits(p) for n, p in view["pools"].items()},
            inpool=view["counts"],
            seeds={k: bits(v) for k, v in view["seeds"].items()},
            one={
                k: thin(v) for k, v in f["one"].items() if k.startswith("seeds") and v
            },
            empty={
                g: [thin(float(np.mean(f["empty"][f"seeds {k} {g}"]))) for k in counts]
                for g in grown
            },
            strongest={
                g: [
                    thin(float(np.mean(f["strongest"][f"seeds {k} {g}"])))
                    for k in counts
                ]
                for g in grown
            },
            leak=thin(f["leak"]),
            known=known,
        ),
    )
    for r in known:
        print(r)
