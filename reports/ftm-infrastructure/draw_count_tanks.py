"""The figures of tutorial 22.5, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, np, packed, rings, settings, shot, thin
from fields import Field
from fit_count import pieces, told
from fit_where import found, part
from scipy.ndimage import label
from scores import inside

from geobench.tutorials.settings import read_settings


FIGURES = {
    "masks": "Is this pixel part of a pad?",
    "split": "One mask, several pads",
    "tanks": "The tanks that a 10 m pixel sees",
    "guess": "Tanks on each pad, guessed and mapped",
    "errors": "How far off each way of counting is",
}
CONFIG = read_settings(__file__)
COUNT = settings("fit_count")


def piece(field, top, left):
    """A piece of the test ground: the map's outlines, how likely each pixel is a pad,
    and the pieces of the mask, as they touch and as the finds split them."""
    n, name = CONFIG["side"], CONFIG["net"]
    a, b, *_ = part("test")
    likely = told(name)[0][top - a : top - a + n, left - b : left - b + n]
    line = fit("count")["masks"][name]["line"]
    boxes, scores = found(name)
    near = inside(boxes, top, left, top + n, left + n) & (scores >= COUNT["seed"])
    seeds = (boxes[near][:, :2] + boxes[near][:, 2:]) / 2 - [top, left]
    small = lambda names: np.unique(names, return_inverse=True)[1].reshape(n, n)
    return dict(
        shot=shot(field.light[:, top : top + n, left : left + n]),
        rings=rings(field.pads, (top, left, top + n, left + n)),
        likely=packed(likely * 100, 1),
        touching=packed(small(label(likely > line)[0]), 1),
        shared=packed(small(pieces(likely > line, seeds)), 1),
    )


def near_tanks(field, top, left):
    """A picture of a pad with the map's tanks on it."""
    n = CONFIG["close"]
    at = field.tanks - [top, left]
    return dict(
        shot=shot(field.light[:, top : top + n, left : left + n]),
        tanks=at[((at > 0) & (at < n)).all(1)].round(2).tolist(),
    )


if __name__ == "__main__":
    f, field = fit("count"), Field("delaware")
    nets = [k for k in f["masks"]]
    each = f["each"]
    some = np.random.default_rng(CONFIG["seed"]).random((2, len(each["tanks"])))
    draw(
        "count_tanks",
        "methane-count-tanks",
        FIGURES,
        dict(
            pieces=[piece(field, *at) for at in CONFIG["pieces"]],
            line=f["masks"][CONFIG["net"]]["line"],
            masks={
                k: dict(
                    iou=thin(v["iou"], 3),
                    touching=v["touching"]["right"],
                    shared=v["shared"]["right"],
                )
                for k, v in f["masks"].items()
            },
            close=[near_tanks(field, *at) for at in CONFIG["pads"]],
            counts={
                k: {q: thin(x, 3) for q, x in v.items()} for k, v in f["counts"].items()
            },
            each={
                k: each[k]
                for k in ("tanks", "size", "colour", "radar", "both", CONFIG["net"])
            },
            shake=some.round(2).tolist(),
            net=CONFIG["net"],
            least=COUNT["least"],
            all={k: f[k] for k in ("pads", "tanks", "with_tanks", "learned")},
            nets=nets,
        ),
    )
