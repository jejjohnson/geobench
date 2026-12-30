"""The best settings of every way, for each day from 18 to 24 June. The hidden strips of a day use those of the day before.

pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:fit
"""

import json
import time

from cores import share
from model import HERE, WAYS, fit, read

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAYS = range(*CONFIG["days"])


def one(task):
    way, number = task
    start, day = time.time(), read(number)
    settings, score, steps = fit(day.x, day.y, *WAYS[way])
    print(
        way,
        number,
        len(day.y),
        round(score, 1),
        steps,
        f"{time.time() - start:.0f} s",
        flush=True,
    )
    return dict(
        way=way,
        day=number,
        readings=len(day.y),
        mean=day.mean,
        score=score,
        steps=steps,
        settings=settings,
    )


if __name__ == "__main__":
    tasks = [
        (way, number) for way in ("neighbours", "both", "inducing") for number in DAYS
    ]
    rows = share(one, tasks)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(rows, indent=1) + "\n")
