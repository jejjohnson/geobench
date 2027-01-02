"""Our answer to the blind test of 35.5: the chain of 35.1, with nothing changed, on a
picture of the test field. It was written and committed before anybody here looked up how
much gas flowed."""

import numpy as np
from chain import Picture, Winds
from fit_scene import (
    CONFIG as CHAIN,
    WINDS,
    Links,
    bar,
    budget,
    crop,
    model_wind,
    trials,
)
from shelf import save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    scene = Picture("casa_grande")
    finds = scene.finds()
    left = [f for f in finds if f["share"] > CHAIN["share"]]
    d = trials(scene, finds, rng)
    links = Links(d, np.ones(len(d["rate"]), bool), CHAIN["like"])
    hrrr = Winds(WINDS["bars"]["fine"]["rule"])
    answers, show = [], CHAIN["show"]
    for f in left:
        at = f["at"]
        place = float(scene.latitude[at]), float(scene.longitude[at])
        wind = model_wind("casa_grande", place, CONFIG["when"])
        winds = hrrr.draw(wind["wind"], CHAIN["draws"], rng)
        mask, sizes = scene.size_up(scene.gas_map, at)
        mass, length = sizes[CHAIN["length"]]
        made = links.draws(mass, length, winds, rng)
        answers.append(
            dict(
                place=place,
                find=f,
                wind=wind,
                winds=bar(winds),
                mass=mass,
                length=length,
                like=int(links.like(mass).sum()),
                answer=bar(made),
                parts=np.quantile(made, np.linspace(0.005, 0.995, 199)),
                budget={
                    k: v
                    for k, v in budget(links, mass, length, winds, rng).items()
                    if k != "shares"
                },
                gas=crop(scene.gas_map, at, show).round().astype(int),
                light=(100 * crop(scene.grey / np.median(scene.grey), at, show))
                .round()
                .astype(int),
                mask=crop(mask, at, show).astype(int),
            )
        )
    save(
        "answer",
        dict(
            noise=scene.noise,
            finds=len(finds),
            shares=[f["share"] for f in finds],
            answers=answers,
        ),
    )
