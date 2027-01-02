"""The figures of tutorial 32.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "sources": "Ten maps of methane",
    "year": "The sources that have a season",
    "rivals": "Two maps of the same source",
    "swamps": "Ten models of the wetlands",
    "adds": "What each source adds at a station",
    "mixer": "Turn the sources up and down",
}
WORDS = {
    "wetlands": "Wetlands",
    "cattle": "Cattle",
    "waste": "Waste",
    "oil_gas": "Oil and gas",
    "coal": "Coal",
    "rice": "Rice",
    "reservoirs": "Reservoirs",
    "termites": "Termites and seeps",
    "small": "Reservoirs, termites",
    "fires": "Fires",
    "other": "Other",
    "soils": "Soils, taken in",
}
PAIR = {
    "coal": ["EDGAR", "GFEI"],
    "oil_gas": ["EDGAR", "GFEI"],
    "rice": ["EDGAR", "GRPI"],
    "wetlands": ["WetCHARTs, the mean of nine", "LPJ"],
}
PLACE = {
    "brw": "Alaska",
    "mhd": "Ireland",
    "hun": "Hungary",
    "tap": "Korea",
    "uta": "Utah",
    "mlo": "Mauna Loa",
    "sey": "Seychelles",
    "spo": "South Pole",
}


if __name__ == "__main__":
    f = fit("emission_maps")
    draw(
        "emission_maps",
        "methane-emission-maps",
        FIGURES,
        dict(
            names=f["names"],
            words=WORDS,
            pair=PAIR,
            place=PLACE,
            maps=packed([f["maps"][n] for n in f["names"]], 100),
            rival_maps=packed(list(f["rival_maps"].values()), 100),
            near=f["near"],
            sites=f["sites"],
            **thin(
                {k: f[k] for k in ("totals", "months", "swamps", "parts", "shape")},
                3,
            ),
            # four digits, so that the page and the figure round alike
            rivals=thin(f["rivals"], 4),
        ),
    )
