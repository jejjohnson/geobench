"""The figures of tutorial 15.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "causes": "Three reasons to be dark",
    "ways": "The same fields, read in five ways",
    "bends": "How freely the ground may bend",
    "leftover": "The same leftover twice",
}


if __name__ == "__main__":
    f = fit("together")
    days = f["days"]
    first = next(iter(days.values()))
    maps = first["maps"]
    draw(
        "together",
        "methane-together",
        FIGURES,
        dict(
            nm=thin(f["nm"], 6),
            shapes=thin(f["shapes"]),
            slopes=thin(first["slopes"]),
            ways=thin(first["ways"] | {"filter": first["filter"]}),
            sweep=thin({name: day["sweep"] for name, day in days.items()}),
            left=thin({name: day["left"] for name, day in days.items()}),
            noise=thin(first["noise"]),
            crop=dict(
                rows=len(maps["all"]),
                columns=len(maps["all"][0]),
                maps={name: packed(values) for name, values in maps.items()},
            ),
        ),
    )
