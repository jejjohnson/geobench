"""The figures of tutorial 18.9, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "fixed": "The same rule in three scenes",
    "alike": "Channels that err together",
    "race": "Leaks kept against false finds passed",
    "moved": "A cut from one scene, used in another",
}


if __name__ == "__main__":
    f = fit("decide")
    draw(
        "decide",
        FIGURES,
        dict(
            nm={s: thin(v, 5) for s, v in f["nm"].items()},
            alike={s: thin(v, 2) for s, v in f["alike"].items()},
            fixed=f["fixed"],
            race={
                s: {
                    k: dict(
                        curve=thin(v["curve"], 3),
                        rates=v["rates"],
                        cut=thin(v["cut"], 3),
                    )
                    for k, v in r.items()
                }
                for s, r in f["compare"].items()
            },
            moved=thin(f["moved"], 3),
            at=f["at"],
        ),
    )
