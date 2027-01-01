"""The figures of tutorial 18.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import bits, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "gallery": "Eight things that the filter took for gas",
    "loud": "False finds on dark pixels",
    "flares": "A flare hides its gas",
    "library": "What the filter reads over other surfaces",
}
SCENES = ("city", "farmland", "desert")
WORDS = {"farmland": "fields"}


def piece(one, scene):
    """One card of the gallery."""
    shade = np.array(one["picture"])
    keep = ("at", "pixels", "top", "reads", "own", "misfit")
    return thin({k: one[k] for k in keep}, 3) | dict(
        scene=WORDS.get(scene, scene),
        map=packed(one["map"], 50),
        outline=bits(one["outline"]),
        photo=[packed(shade[..., k] * 100, 2) for k in range(3)],
        light=thin(one["light"], 3),
        ground=thin(one["ground"], 3),
    )


if __name__ == "__main__":
    f = {name: fit(f"fools_{name}") for name in SCENES}
    order = [(s, w) for s in SCENES for w in f[s]["shown"]]
    draw(
        "fools",
        FIGURES,
        dict(
            nm={WORDS.get(s, s): thin(f[s]["nm"], 5) for s in SCENES},
            window=[f["city"]["window"][0], f["city"]["window"][-1]],
            shown={w: piece(f[s]["shown"][w], s) for s, w in order},
            kinds={
                s: [
                    thin(
                        {
                            k: r[k]
                            for k in ("own", "top", "dark", "across", "share_column")
                        },
                        3,
                    )
                    for r in f[s]["kinds"]
                ]
                for s in SCENES
            },
            line={s: thin(f[s]["line"]) for s in SCENES},
            still={s: f[s]["still"] for s in SCENES},
            flares=[
                thin({k: r[k] for k in ("low", "reads")}, 3)
                | dict(
                    scene=s,
                    map=packed(r["map"], 50),
                    light=thin(r["light"], 3),
                    ground=thin(r["ground"], 3),
                )
                for s in SCENES
                for r in f[s]["flares"]
            ],
            library={
                s: {
                    k: dict(
                        false=thin(v["false"], 3),
                        reads=thin(np.quantile(v["reads"], np.linspace(0, 1, 101)), 3),
                        count=v["count"],
                    )
                    for k, v in r["kinds"].items()
                }
                | dict(noise=thin(r["noise"]))
                for s, r in fit("fools_surfaces").items()
            },
        ),
    )
