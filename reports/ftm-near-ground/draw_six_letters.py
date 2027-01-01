"""The figures of tutorial 2.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_letters import CONFIG as FIT, LETTERS

from geobench.tutorials.digits import thin


FIGURES = {
    "smell": "Six letters, one leak",
    "hours": "The letter of each hour",
    "table": "Two ways to the letter",
    "felt": "Does the letter know the wind?",
    "balloon": "Where the mixing stops",
    "heights": "ERA5's mixing height against the balloons",
    "lid": "How far the plume gets before the lid matters",
}


if __name__ == "__main__":
    f = fit("letters")
    lids = f["lids"]
    draw(
        "six_letters",
        "methane-six-letters",
        FIGURES,
        dict(
            letters=LETTERS,
            rule=FIT["plume"],
            far=thin(f["far"]),
            plumes=thin(f["plumes"]),
            share=thin(f["share"]),
            both=f["both"],
            felt=thin(f["felt"]),
            lids=dict(
                critical=lids["critical"],
                shown=thin(lids["shown"]),
                **{
                    k: thin({n: v for n, v in lids[k].items() if n != "month"})
                    for k in ("evening", "morning")
                },
            ),
            lid=thin(f["lid"]),
            noticed=FIT["lid"]["far"],
        ),
    )
