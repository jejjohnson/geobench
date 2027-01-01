"""The figures of tutorial 22.6, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, jpeg, rings, settings, shot, thin
from fetch_lights import CONFIG as LIGHTS
from fields import Field
from fit_beyond import cells, excess, flames

from geobench.tutorials.settings import read_settings


FIGURES = {
    "ground": "The same ground in colour and in radar",
    "echo": "How loud the loudest pixel is",
    "finder": "What radar adds to the finder",
    "night": "The oil field at night",
    "glow": "Light at night, by the pads around",
    "hot": "Hot spots at night, flames by day",
    "flame": "A flame, close up",
}
CONFIG = read_settings(__file__)
FIT = settings("fit_beyond")


def grey(values, low, high):
    """One band as a picture."""
    share = np.clip((values - low) / (high - low), 0, 1)
    return dict(
        src=jpeg(np.repeat(share[..., None], 3, 2)),
        rows=share.shape[0],
        columns=share.shape[1],
    )


def piece(field, top, left):
    """Colour and radar of one piece of ground, and its pads and tanks."""
    n = CONFIG["side"]
    window = slice(top, top + n), slice(left, left + n)
    at = field.tanks - [top, left]
    return dict(
        colour=shot(field.light[:, *window]),
        radar=grey(field.radar[0][window], *CONFIG["echo"]),
        rings=rings(field.pads, (top, left, top + n, left + n)),
        tanks=at[((at > 0) & (at < n)).all(1)].round(1).tolist(),
    )


if __name__ == "__main__":
    f, field = fit("beyond"), Field("delaware")
    with np.load(HERE / "lights.npz") as file:
        light = np.nanmedian(file["light"], 0)
    at, over, fire = cells(), excess(), flames(field)
    low, high = CONFIG["light"]
    corner = [np.abs(at - p).sum(-1) for p in ([0, 0], [field.side, field.side])]
    box = [int(v) for c in corner for v in np.unravel_index(c.argmin(), c.shape)]
    # a degree of longitude is shorter than one of latitude: leave columns out
    west, south, _, north = LIGHTS["box"]
    narrow = np.cos(np.radians((south + north) / 2))
    kept = (np.arange(round(light.shape[1] * narrow)) / narrow).astype(int)
    towns = [
        [
            name,
            round((north - y) / LIGHTS["step"]),
            round((x - west) / LIGHTS["step"] * narrow),
        ]
        for name, (x, y) in CONFIG["towns"].items()
    ]
    here = ((at > 0) & (at < field.side)).all(-1)
    order = np.sort(over, 0)[::-1]  # the excess that was reached in one night, two, ...
    some = here & (order[0] > FIT["lines"][0])
    spot = CONFIG["flame"]
    r, c, n = *spot, CONFIG["close"]
    draw(
        "beyond_colour",
        "methane-beyond-colour",
        FIGURES,
        dict(
            pieces=[piece(field, *p) for p in CONFIG["pieces"]],
            radar=dict(
                edges=f["radar"]["edges"],
                shares=f["radar"]["shares"],
                middle={
                    p: {k: thin(v, 3) for k, v in m.items()}
                    for p, m in f["radar"]["middle"].items()
                },
                counts=f["radar"]["counts"],
                tells={p: thin(v["tanks"], 3) for p, v in f["radar"]["tells"].items()},
            ),
            finder={
                k: dict(
                    precision=thin(v["precision"], 3),
                    recall=thin(v["recall"], 3),
                    f1=thin(v["f1"], 3),
                    mean=thin(v["mean"], 3),
                    sizes=v["sizes"],
                )
                for k, v in f["finder"].items()
            },
            sides=settings("fit_where")["sides"],
            night=dict(
                **grey(
                    np.log10(np.maximum(light, low))[:, kept],
                    np.log10(low),
                    np.log10(high),
                ),
                box=[box[0], round(box[1] * narrow), box[2], round(box[3] * narrow)],
                metres=LIGHTS["step"] * 111320,
                towns=towns,
            ),
            glow=[
                dict(cells=g["cells"], light=[thin(v, 3) for v in g["light"]])
                for g in f["light"]
            ],
            pads=FIT["pads"],
            # hot cells: where they are in the field, and the excess in 1 to 5 nights
            hot=[
                [
                    *np.round(at[i, j]).astype(int).tolist(),
                    *(round(float(v), 2) for v in order[:, i, j]),
                ]
                for i, j in np.argwhere(some)
            ],
            flames=np.round(fire).astype(int).tolist(),
            side=field.side,
            heat=dict(
                chance=thin(f["heat"]["chance"], 2),
                by_pad=thin(f["heat"]["by_pad"], 2),
                close=FIT["by_pad"],
                reach=FIT["reach"],
                least=FIT["lines"][0],
                shown=CONFIG["shown"],
            ),
            flame=dict(
                seen=shot(field.light[:, r - n : r + n, c - n : c + n]),
                warm=shot(
                    field.light[:, r - n : r + n, c - n : c + n],
                    bands=(5, 4, 2),
                    top=CONFIG["hot"],
                ),
            ),
        ),
    )
