"""The figures of tutorial 24.7, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit, packed
from fit_emulator import CONFIG

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack


FIGURES = {
    "live": "A footprint while you wait",
    "maps": "A wind that nobody has run before",
    "runs": "How many runs to learn from?",
    "sites": "Does the right site come out?",
    "time": "When it pays",
    "far": "Outside of what it has seen",
}
UNIT = 1e6 * 1000 / 3600  # mg m-2 for 1,000 kg/h, from kg m-2 for 1 kg/s
WORDS = {
    "particles": ("the particles themselves", "f4"),
    "network": ("the network", "f3"),
    "between": ("the plain interpolation", "f2"),
    "smooth": ("the smoothed one", "f1"),
    "straight": ("as if the wind never turned", "f1"),
}
LEARNED = "network", "between", "smooth"


def small(layer):
    """The weights of a layer in one byte each, with a scale for every row."""
    w = np.array(layer["weight"])
    scale = np.abs(w).max(1) / 127 + 1e-12
    return dict(
        weight=pack(w / scale[:, None], "i1"),
        scale=pack(scale, "f4"),
        bias=pack(layer["bias"], "f4"),
        rows=w.shape[0],
        columns=w.shape[1],
    )


if __name__ == "__main__":
    f = fit("emulator")
    middle = lambda v: float(np.median(v))
    shape = CONFIG["along"][2], CONFIG["aside"][2]
    s, last, net = f["shown"], f["table"][-1], f["network"]
    k = int(np.abs(np.array(f["winds"])[:, 2]).argmax())
    size = sum(np.size(v) for l in net["layers"] for v in l.values())
    table = [
        dict(cases=t["cases"], **{n: middle(t[n]) for n in LEARNED}) for t in f["table"]
    ]
    top = max(v for t in table for v in (t[n] for n in LEARNED))
    draw(
        "emulator",
        "methane-footprint-emulator",
        FIGURES,
        dict(
            grid=dict(along=shape[0], aside=shape[1]),
            full=250,
            ranges=CONFIG["winds"],
            network=dict(
                layers=[small(l) for l in net["layers"]],
                mean=net["mean"],
                scale=net["scale"],
                out=net["out"] * UNIT,
                size=size,
            ),
            shown=dict(
                wind=thin(s["wind"], 3),
                errors=thin(
                    [
                        *[last[n][k] for n in LEARNED],
                        f["errors"]["straight"][k],
                    ],
                    3,
                ),
                **{
                    n: packed(np.array(s[n]).reshape(shape) * UNIT, 20.0) for n in WORDS
                },
            ),
            table=thin(table),
            floor=thin({n: middle(v) for n, v in f["errors"].items()}),
            top=float(np.ceil(top * 10 + 0.3) / 10),
            rows=[v / 10 for v in range(0, int(top * 10) + 2)],
            leaks=CONFIG["leaks"],
            sites=thin(
                [
                    dict(
                        words=w,
                        colour=c,
                        value=f["sites"][n]["right"],
                        ratio=f["sites"][n]["ratio"][1],
                    )
                    for n, (w, c) in WORDS.items()
                ]
            ),
            time=thin(
                dict(
                    particles=f["speed"]["particles"],
                    network=f["speed"]["network"],
                    learn=last["runs"] * f["speed"]["particles"] + last["fitted"],
                )
            ),
            far=thin(
                [
                    dict(words=f"{w}, {where}", value=v, colour=c)
                    for w, c, n in zip(
                        ("network", "interpolation", "smoothed"),
                        ("f3", "f2", "f1"),
                        LEARNED,
                        strict=True,
                    )
                    for where, v in (
                        (
                            "winds like those it saw",
                            middle(last[n]),
                        ),
                        (
                            f"a turn of {CONFIG['far']:.0f}° in an hour",
                            middle(last["far"][n]),
                        ),
                    )
                ]
            ),
        ),
    )
    print(
        thin(table),
        {n: middle(v) for n, v in f["errors"].items()},
        f["speed"],
        f["sites"],
        {n: middle(v) for n, v in last["far"].items()},
        size,
    )
