"""The figures of tutorial 19.4, from the saved numbers. Nothing is computed here."""

from drawing import LENGTHS, draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "height": "The wind that carries the gas",
    "fit": "The wind that makes the sum right",
    "swap": "The wind of one length, used with another",
    "masks": "The same wind with another mask",
    "budget": "Which error leads",
    "holds": "Does the error bar hold?",
    "published": "Four published leaks, three lengths",
}


if __name__ == "__main__":
    f = fit("wind")
    half = lambda of: {n: thin(of[n]) for n in LENGTHS}
    draw(
        "effective_wind",
        "methane-effective-wind",
        FIGURES,
        dict(
            heights=thin(f["heights"]),
            winds=thin(f["winds"]),
            learn="".join(map(str, f["learn"])),
            lines=f["known"],
            fits={
                n: thin({k: v for k, v in f["fits"][n].items() if k != "log off"})
                for n in LENGTHS
            },
            swap={n: half(f["swap"][n]) for n in LENGTHS},
            others={r: half(o) for r, o in f["others"].items()},
            budget={n: thin(f["budget"][n]) for n in LENGTHS},
            levels=f["levels"],
            published=thin(f["published"]),
        ),
    )
