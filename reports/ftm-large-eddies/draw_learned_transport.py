"""The figures of tutorial 6.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_emulator import CONFIG as LEARN
from grid import CONFIG as SHARED
from transport import BOX, CONFIG as AIR

from geobench.tutorials.digits import thin


FIGURES = {
    "copies": "The same leak by teacher and copies",
    "minutes": "How the copies drift",
    "prints": "Where a sensor looks",
    "both": "Right gas, wrong slopes",
    "sites": "Nine sites and twelve sensors",
}
NAMES = ("plain", "values", "slopes", "walls", "shares")
SHOWN = 8


if __name__ == "__main__":
    f, ppm = fit("emulator"), SHARED["ppm"]
    with np.load(HERE / "fits/emulator_maps.npz") as file:
        maps = dict(file)
    top = float(np.quantile(maps["foot"][:SHOWN, :3], 0.999))
    draw(
        "learned_transport",
        "methane-learned-transport",
        FIGURES,
        dict(
            box=BOX, rim=AIR["rim"], rate=AIR["rate"], best=f["best"], sites=LEARN["sites"],
            leaks=[[int(v) for v in np.argwhere(q)[0]] for q in maps["q"][:SHOWN]],
            gas={n: [reading(m * ppm) for m in maps[k][:SHOWN]] for n, k in dict(teacher="c", **{n: f"c_{n}" for n in NAMES}).items()},
            sensors=[[[int(v) for v in np.argwhere(e)[0]] for e in row[:3]] for row in maps["eye"][:SHOWN]],
            # s: kg/m2 at the sensor for each kg/m2/s of leak in a box, as a share of a strong one
            feet={n: [[reading(m / top * 1000) for m in row[:3]] for row in maps[k][:SHOWN]] for n, k in dict(teacher="foot", **{n: f"foot_{n}" for n in NAMES}).items()},
            score={n: dict(
                gas=thin(f[n]["usual"]["gas"], 3), one=thin(f[n]["usual"]["one"], 3), each=thin(f[n]["usual"]["each"], 3), slopes=thin(f[n]["usual"]["slopes"]), kept=thin(f[n]["usual"]["kept"]),
                hard=thin([f[n]["hard"]["gas"][-1], f[n]["hard"]["slopes"]]), twice=thin(f[n]["twice"]),
            ) for n in NAMES},
            nine={n: dict(found=thin(f[n]["sites"]["found"][:SHOWN], 3), half=thin(float(np.median(np.abs(np.subtract(f[n]["sites"]["found"], f[n]["sites"]["real"])))))) for n in (*NAMES, "teacher")},
            real=thin(f["teacher"]["sites"]["real"][:SHOWN], 3),
        ),
    )
