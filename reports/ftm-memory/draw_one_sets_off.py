"""The figures of tutorial 27.4, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin
from site_record import TAILS


FIGURES = {
    "echo": "A leak and its echoes",
    "after": "After a leak, more leaks?",
    "fake": "An echo that the wind made",
    "blocks": "On days it has not seen",
}


if __name__ == "__main__":
    f = fit("after")
    ends = {}
    for effect in sorted({m["effect"] for m in f["made"]}):
        for way in ("counted", "joined"):
            rows = [m[way] for m in f["made"] if m["effect"] == effect]
            at = lambda key: [
                sorted(r[key] for r in rows)[round(t * (len(rows) - 1))]
                for t in (TAILS[0], 0.5, TAILS[1])
            ]
            ends[f"{way} {effect:g}"] = dict(
                effect=at("effect"), gain=at("gain"), leaks=at("leaks")
            )
    draw("one_sets_off", "methane-one-sets-off", FIGURES, thin(dict(f, made=ends), 4))
