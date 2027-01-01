"""The figures of tutorial 22.1, from the saved numbers. Nothing is computed here."""

from drawing import HERE, draw, fit, np, shot, thin
from fields import Field

from geobench.tutorials.settings import read_settings


FIGURES = {
    "guide": "Nine sites that leak, from above",
    "coarse": "The same sites in larger pixels",
    "sizes": "How large they are, against a pixel",
    "mixed": "A tank in a pixel",
    "light": "What colour they are",
}
CONFIG = read_settings(__file__)


def pictures():
    """Each site of the guide."""
    with np.load(HERE / "guide.npz") as file:
        light = dict(zip(file["kind"], file["light"], strict=True))
    field, out = Field("delaware").light, {}
    for name, (row, column) in CONFIG["spots"].items():
        half = CONFIG["half"]
        light[name] = field[:, row - half : row + half, column - half : column + half]
    for name in CONFIG["order"]:
        more = {"bands": (5, 4, 2), "top": CONFIG["hot"]} if name == "flare" else {}
        out[name] = shot(light[name], **more)
    return out


if __name__ == "__main__":
    f = fit("above")
    draw(
        "from_above",
        "methane-from-above",
        FIGURES,
        dict(
            shots=pictures(),
            sizes={
                k: dict(count=v["count"], sides=[thin(s, 3) for s in v["sides"]])
                for k, v in f["sizes"].items()
            },
            lights=[
                dict(
                    name=k,
                    where=v["where"],
                    of={
                        q: [thin(x, 3) for x in v[q]]
                        for q in ("pad", "tank", "ground")
                        if q in v
                    },
                )
                for k, v in f["lights"].items()
            ],
        ),
    )
