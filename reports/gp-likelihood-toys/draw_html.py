"""Interactive versions of the maps, drawn from the saved fits: nothing is fitted here.

    pixi run dvc repro reports/gp-likelihood-toys/dvc.yaml     # draws what is out of date
    python draw_html.py                                        # reads the table and fits/, writes html/

The predictions are those of `draw_maps.py`; the page is that of `geobench.figures.interactive`.
"""

import numpy as np
import pandas as pd
from geobench.figures.interactive import colour_scale, write_figure
from draw_maps import HERE, MAPS, TARGETS, grid, inside, lat, lon, surface, table
from saved_fits import load
from scipy.ndimage import distance_transform_edt


SPAIN = dict(
    kind="maps",
    box=[-9.6, 4.6, 35.8, 44.0],
    aspect=1.3,
    axes="lonlat",
    columns=3,
    outline=grid["border"],
    cut=True,
)
NOTES = {
    "gaussian": "With a Gaussian likelihood.",
    "bernoulli": "With a Bernoulli likelihood. A wet day has 1 mm of rain or more.",
    "heavy_poisson": "With a Poisson likelihood.",
    "gev": "With a GEV likelihood. The map shows the mean of the GEV, and the uncertainty covers its location only, "
    "not the spread of a single year's maximum.",
}


def field(values, name):
    """A map of Spain, carried a few cells past the coast so that the outline cuts it."""
    near = distance_transform_edt(~inside) <= 6
    return dict(
        kind="field",
        values=np.where(near, values, np.nan),
        x=lon[[0, -1]],
        y=lat[[0, -1]],
        name=name,
    )


def places(rows):
    return dict(x=rows["longitude"].to_numpy(), y=rows["latitude"].to_numpy())


def dots(rows, values, name, labels, size=3.4):
    return dict(
        kind="dots",
        **places(rows),
        values=np.asarray(values, float),
        size=size,
        name=name,
        labels=labels,
        edge=True,
    )


def stations(rows):
    return [
        f"{station}, {height:,.0f} m high"
        for station, height in zip(rows["station"], rows["height_m"])
    ]


def panel(title, line, scale, *layers):
    return dict(title=title, line=line, scale=scale, layers=list(layers))


def one_target(name, column, link, what, unit, cmap):
    centre, spread = surface(load(HERE / "fits" / f"{name}.all.0.npz"), link)
    rows = table[table[column].notna()]
    hidden = pd.read_csv(HERE / "fits" / f"{name}.squares.predictions.csv").merge(
        table, on="station"
    )
    miss = hidden["gp"] - hidden["observed"]
    told = [
        f"{s}: observed {o:g}, predicted {p:.2f}"
        for s, o, p in zip(stations(hidden), hidden["observed"], hidden["gp"])
    ]
    chance = link == "chance"
    low, high = (
        (0, 1)
        if chance
        else np.percentile(np.concatenate([centre[inside], rows[column]]), [0.5, 99.5])
    )
    reach = np.percentile(np.abs(miss), 97)
    write_figure(
        HERE / "html" / f"{name}.html",
        what,
        NOTES[name],
        **SPAIN,
        panels=[
            panel(
                "Prediction from all stations",
                "Dots: observed, same colours.",
                colour_scale(cmap, low, high, unit, "neither" if chance else "both"),
                field(centre, "predicted"),
                dots(rows, rows[column], "observed", stations(rows)),
            ),
            panel(
                "How unsure the map is",
                "One standard deviation of the predicted value.",
                colour_scale(
                    "Purples", 0, np.percentile(spread[inside], 99.5), unit, "max"
                ),
                field(spread, "standard deviation"),
            ),
            panel(
                "Error where the station was hidden",
                f"Whole 200 km squares hidden. Typical error (RMSE) {np.sqrt(np.mean(miss**2)):.2f}.",
                colour_scale(
                    "RdBu_r", -reach, reach, f"predicted minus observed, {unit}"
                ),
                dots(hidden, miss, "error", told, 3.8),
            ),
        ],
    )


def ring():
    fault = table[table["one_day_flag"].notna()]
    return dict(
        kind="rings",
        **places(fault),
        name="faulty reading",
        labels=[f"faulty reading, {v:g} °C" for v in fault["one_day_high_c"]],
    )


def faulty_station():
    gaussian, student = (
        surface(load(HERE / "fits" / f"fault_{n}.all.0.npz"), "same")[0]
        for n in ("gaussian", "student_ep")
    )
    scale = colour_scale("inferno", -6, 20, "°C")
    seen = dots(table, table["one_day_high_c"], "observed", stations(table))
    gap = gaussian - student
    reach = np.abs(gap[inside]).max()
    write_figure(
        HERE / "html/student_t.html",
        "Daytime high on 8 March 2016, with one wrong reading left in",
        "The circle marks the wrong reading. Gaussian noise bends the map to it, and Student-t noise does not.",
        **SPAIN,
        panels=[
            panel(
                "Gaussian: bends to the faulty station",
                "Dots: observed, same colours.",
                scale,
                field(gaussian, "predicted"),
                seen,
                ring(),
            ),
            panel(
                "Student-t: ignores it",
                "Dots: observed, same colours.",
                scale,
                field(student, "predicted"),
                seen,
                ring(),
            ),
            panel(
                "Gaussian minus Student-t",
                "The warm patch that one wrong reading makes.",
                colour_scale("RdBu_r", -reach, reach, "°C", "neither"),
                field(gap, "Gaussian minus Student-t"),
                ring(),
            ),
        ],
    )


def five_targets():
    panels = []
    for column, likelihood, what, unit, cmap in TARGETS:
        rows = table[table[column].notna()].sort_values(
            "one_day_flag", na_position="first"
        )  # the fault on top
        scale = colour_scale(
            cmap, rows[column].min(), rows[column].max(), unit, "neither"
        )
        panels.append(
            panel(
                f"{likelihood} ({len(rows)} stations)",
                what,
                scale,
                dots(rows, rows[column], "observed", stations(rows)),
            )
        )
    panels[-1]["layers"].append(ring())
    write_figure(
        HERE / "html/five_targets.html",
        "Same stations, five measurements",
        "One target for each likelihood. Half the stations are in the north-east, so hide whole squares and not random stations.",
        **SPAIN | {"box": [-9.6, 4.6, 35.0, 44.0]},
        panels=panels,
    )


if __name__ == "__main__":
    for one in MAPS:
        one_target(*one)
    faulty_station()
    five_targets()
