"""The figures of tutorial 4.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit
from fit_film import CONFIG as FILM
from fit_rows import CONFIG as ROWS
from puffs import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "puff": "One puff goes by",
    "row": "A row of puffs becomes a plume",
    "gap": "How far apart may they be?",
    "often": "How often to let one go",
    "front": "A leak that has just begun",
    "ribbon": "How wide is a puff?",
}


if __name__ == "__main__":
    f, film = fit("rows"), fit("film")
    tried = [
        [q["gap"], q["rough"], letter, at]
        for letter, rows in f["tried"].items()
        if letter in ROWS["shown"]
        for at, row in zip(ROWS["gaps"]["at"], rows, strict=True)
        for q in row
    ]
    draw(
        "one_puff",
        "methane-one-puff",
        FIGURES,
        dict(
            station=SHARED["station"],
            rule=ROWS["rule"],
            reach=ROWS["reach"],
            tried=thin(tried),
            many=thin(f["many"]),
            bins=film["bins"],
            clocks=FILM["clocks"],
            masked=thin([frame["masked"]["D"]["wide"] for frame in film["frames"]]),
            ribbon=thin([frame["wide"] for frame in film["frames"]]),
        ),
    )
