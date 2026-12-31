"""The figures of tutorial 9.3, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "lines": "Two wavenumbers of spectrum, by layers and by a slab",
    "clean": "How much too much light a slab takes from clean air",
    "plume": "What a slab makes of a plume",
    "needed": "How many layers each satellite needs",
}


if __name__ == "__main__":
    f, one = fit("slab_or_layers"), fit("layers")
    draw(
        "slab_or_layers",
        "methane-slab-or-layers",
        FIGURES,
        dict(
            air_mass=round(f["air_mass"], 5),
            axis=thin(f["axis"]),
            satellites={
                n: thin(
                    {
                        k: s[k]
                        for k in (
                            "gas",
                            "gas_error",
                            "signal",
                            "read",
                            "counts",
                            "plume_counts",
                        )
                    }
                )
                for n, s in f["satellites"].items()
            },
            nu=[round(v, 2) for v in one["nu"]],
            layers=thin([sum(t) for t in zip(*one["tau"], strict=True)]),
            slab=thin(one["close"]["slab"]),
            middle=thin(one["close"]["middle"]),
        ),
    )
