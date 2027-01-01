"""The figures of tutorial 21.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit
from figures import packed
from window import CELLS, CONFIG as WINDOW, RATES, TIMES

from geobench.tutorials.digits import thin


FIGURES = {
    "tape": "When did this gas leave?",
    "calm": "A leak with a burst, from a few pictures",
    "film": "Torn gas beside the grid model",
    "torn": "The same leak in torn gas",
    "bars": "Do the bars hold the truth?",
    "wrong": "A wrong wind, and gas that was there before",
}
FILM = slice(4, 9)  # the pictures with the burst and one on each side


if __name__ == "__main__":
    f = fit("changing")
    tape = np.array(f["film"]["tape"])
    some = np.flatnonzero(tape.sum(0) > 1e-4)
    some = slice(some[0], some[-1] + 1)
    parts = ("rates", "bar", "event", "event_bar")
    story = lambda one: thin({k: one[k] for k in parts})
    map_ = lambda gas: packed(np.clip(np.array(gas) * 1e6, None, 3000), 10.0)  # mg m-2
    judged = ("off", "holds", "event", "event_holds", "event_bar")
    scores = lambda one: thin({k: one[k] for k in judged}, 3)
    draw(
        "changing_leak",
        "methane-changing-leak",
        FIGURES,
        dict(
            rows=CELLS[0],
            columns=CELLS[1],
            size=WINDOW["size"],
            source=WINDOW["source"],
            rates=f["rates"],
            true=f["true"],
            kg=f["kg"],
            taken=f["film"]["taken"],
            left=(RATES[some] / 60).tolist(),
            tape=packed(tape[:, some] * 1e6, 100.0),
            times=(TIMES[FILM] / 60).tolist(),
            film=[map_(p) for p in f["film"]["torn"][FILM]],
            smooth=[map_(p) for p in f["film"]["smooth"][FILM]],
            calm={w: story(v) for w, v in f["calm"].items()},
            torn={
                w: {
                    n: scores(o)
                    | dict(shown=story(o["shown"]), checked=scores(o["checked"]))
                    | dict(by=thin(o["checked"]["by"], 3))
                    for n, o in v.items()
                }
                for w, v in f["torn"].items()
            },
            alone=thin(f["alone"]),
            winds=[dict(wind=o["wind"]) | scores(o) for o in f["winds"]],
            air={n: scores(o) for n, o in f["air"].items()},
        ),
    )
