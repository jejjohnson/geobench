"""The figures of tutorial 11.2, from the saved numbers. Nothing is computed here but the greens."""
from figures import draw, fit, flat
from gas import HERE

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "fields": "Pick a day, and a day to compare it with",
    "lag": "How far apart may the two days be?",
    "frame": "A scale factor that has seen the leak",
    "ghosts": "A reference day with gas in it",
}


if __name__ == "__main__":
    f, maps = fit("reference_day")
    low = float(min(maps["fields"].min(), 0.0))
    few = f["points"]["fields"], f["points"]["desert"][:: CONFIG["every"]]
    draw(
        "reference_day",
        "methane-reference-day",
        FIGURES,
        dict(
            size=maps["fields"].shape[1],
            days=[d | dict(path=round(d["path"], 3)) for d in f["days"]],
            low=low,
            step=CONFIG["step"],
            ratios=flat(maps["fields"] - low, "u1", 1 / CONFIG["step"]),
            greens=flat(maps["green"], "i1", 1 / CONFIG["green_step"]),
            green_step=CONFIG["green_step"],
            axis=thin(f["axis"]),
            curves=thin(f["curves"]),
            first=CONFIG["first"],
            full=CONFIG["full"],
            groups=thin(f["groups"], 3),
            points=dict(fields=thin(few[0], 3), desert=thin(few[1], 3)),
            alone=thin(f["alone"], 3),
            desert_fake=thin(f["flare"]["without"], 3),
            frames=thin(f["frames"], 3),
            ghosts=dict(
                size=maps["many"].shape[0],
                clean=f["ghosts"]["clean"],
                many=f["ghosts"]["many"],
                count=read_settings(HERE / "fit_reference_day.py")["ghosts"]["many"],
                each={e["day"]: round(e["mass"]) for e in f["ghosts"]["each"]},
                reference=read_settings(HERE / "fit_two_bands.py")["reference"],
                maps={
                    k: flat(v, "i2", 0.5)
                    for k, v in maps.items()
                    if k not in ("fields", "green")
                },
            ),
        ),
    )
