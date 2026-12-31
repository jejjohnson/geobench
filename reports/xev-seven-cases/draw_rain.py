"""The figures of tutorial 24.2, from the saved fits. Nothing is fitted here."""

from cases import HERE, read
from panels import draw, thin

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CENTRE = read_settings(HERE / "fetch_rain.py")["centre"]
FIGURES = {
    "gauges": "The gauges round València",
    "record": "The wettest day of each month at Turís",
    "curves": "One law, with and without the event",
    "answers": "The same question, asked fifteen ways",
    "chosen": "Records that somebody studies because of a storm",
    "network": "The rarest rain of each year in the network",
}


def named(fit):
    """The versions of the fit as the page calls them."""
    words = dict(
        before="Record until 2023",
        left_out="Until 2025, event left out",
        inside="Until 2025, event in",
        news_300="Event in, told: above 300 mm",
        news_500="Event in, told: above 500 mm",
        wide="Event in, wider prior",
        wide_before="Until 2023, wider prior",
    )
    out = [(w, fit["fits"][k]) for k, w in words.items()]
    for share, both in fit["lines"].items():
        out.append((f"Event in, line at {100 * float(share):.0f} %", both["inside"]))
    for share, both in fit["lines"].items():
        out.append((f"Until 2023, line at {100 * float(share):.0f} %", both["before"]))
    return [dict(name=w, period=thin(f["period"], 3), level=thin(f["level"], 4)) for w, f in out]


if __name__ == "__main__":
    fit = read("rain")
    places = local_map([g["lat"] for g in fit["gauges"]], [g["lon"] for g in fit["gauges"]], CENTRE)
    draw(
        "valencia_rain",
        "valencia-october-2024",
        FIGURES,
        dict(
            event=thin(fit["event"], 4),
            gauges=[dict(name=g["name"], x=round(float(x), 1), y=round(float(y), 1), top=g["top"], event=g["event"], months=g["months"]) for g, (x, y) in zip(fit["gauges"], places, strict=True)],
            own=[[r["year"] + (r["month"] - 0.5) / 12, r["top"]] for r in fit["own"]],
            heights=thin(fit["heights"], 4),
            curves=thin(fit["curves"], 4),
            answers=named(fit),
            made=thin(fit["made"], 3),
            network=thin({k: fit["network"][k] for k in ("years", "least", "passed", "gauge_years")}, 3),
        ),
    )
