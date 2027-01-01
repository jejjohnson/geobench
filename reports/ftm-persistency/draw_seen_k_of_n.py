"""The figures of tutorial 26.1, from the saved numbers. Nothing is computed here."""

from counts import CONFIG as COUNTS
from figuring import draw, fit, thin


FIGURES = {
    "record": "A hundred and twenty-one passes, one share",
    "short": "If you only had fifteen of them",
    "range": "How sure is a share?",
    "holds": "Does the range hold the truth?",
    "sources": "The sources at the top of the list",
}


if __name__ == "__main__":
    f = fit("share")
    s = f["sources"]
    draw(
        "seen_k_of_n",
        "methane-seen-k-of-n",
        FIGURES,
        dict(
            level=COUNTS["level"],
            z=f["z"],
            days=f["days"],
            hit=f["hit"],
            so_far=thin(f["so_far"], 3),
            passes=f["passes"],
            hits=f["hits"],
            whole=thin(f["whole"], 4),
            short=thin(f["short"], 4),
            curves=thin(f["curves"], 4),
            nothing=thin(f["nothing"], 4),
            widths=thin(f["widths"], 4),
            sources=thin(s, 4),
        ),
    )
