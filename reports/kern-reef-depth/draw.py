"""The figures of pages 9.3 and 9.4, a module for each page: `pixi run dvc repro reports/kern-reef-depth/dvc.yaml:draw`."""

import base64
import io
import json
import sys

import numpy as np
from PIL import Image
from reef import HERE, logs, reef, split

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG, BASE = read_settings(__file__), read_settings(HERE / "inputs.py")
SHOWN = ("lengths", "network", "log_lengths")


def photo(box):
    """Red, green and blue of the first day, as a JPEG in base64."""
    with np.load(HERE / "data/reef.npz") as f:
        colours = f["light"][0, [3, 2, 1]][:, *box] / 1e4
    seen = np.clip(colours.transpose(1, 2, 0) / CONFIG["most_red"], 0, 1) ** 0.6
    out = io.BytesIO()
    Image.fromarray((255 * seen).astype(np.uint8)).save(out, "JPEG", quality=80)
    return base64.b64encode(out.getvalue()).decode()


def inputs():
    said = json.loads((HERE / "fits/inputs.json").read_text())
    use, light, depth, square = reef()
    learn, ask = split(square, 0, BASE["main"])
    rows, columns = np.flatnonzero(use.any(1)), np.flatnonzero(use.any(0))
    box = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)

    def cells(values):
        """Every second cell, in tenths of a metre plus one; zero where we have none."""
        picture = np.zeros(use.shape)
        picture[use] = 1 + np.clip(10 * np.asarray(values), 0, 254)
        return pack(picture[box][::2, ::2], np.uint8)

    shown = {g["way"]: g for g in said["shown"]}
    pick = lambda way, n, k: [g[k] for g in said["jobs"] if (g["way"], g["samples"]) == (way, n)]  # fmt: skip
    ways, counts = list(shown), sorted({g["samples"] for g in said["jobs"]})
    network = shown["network"]["curve"]
    return dict(
        shape=use[box][::2, ::2].shape,
        photo=photo(box),
        maps=dict(survey=cells(depth)) | {k: cells(shown[k]["map"]) for k in SHOWN},
        light=pack(light[learn], scale=1e4),
        depth=pack(depth[learn], scale=1000),
        square=square[learn].tolist(),
        new=dict(
            light=pack(light[ask[:1000]], scale=1e4),
            depth=pack(depth[ask[:1000]], scale=1000),
        ),  # fmt: skip
        steps=[c["step"] for c in network],
        sees=[pack(c["sees"], scale=1000) for c in network],
        curves={
            k: [[round(c["seen"], 3), round(c["hidden"], 3)] for c in shown[k]["curve"]]
            for k in ("network", "seen")
        },  # fmt: skip
        counts=counts,
        errors={
            k: [np.round(pick(k, n, "error"), 3).tolist() for n in counts] for k in ways
        }
        | {
            k: [
                [round(s[k], 3) for s in said["simple"] if s["samples"] == n]
                for n in counts
            ]
            for k in ("line", "mean")
        },  # fmt: skip
    )


def wide():
    said = json.loads((HERE / "fits/wide.json").read_text())
    units = sorted({g["units"] for g in said["jobs"]} - {0})
    pick = lambda m, k: [g[k] for g in said["jobs"] if g["units"] == m]
    three = lambda v: np.round(v, 3).tolist()
    use, light, depth, square = reef()
    learn, ask = split(square, 0, len(said["depth"]))
    return dict(
        units=units,
        along=three(said["along"]),
        depth=three(said["depth"]),
        path=three(said["path"]),
        curves={m: three(pick(m, "path")[0]) for m in (0, *units)},
        shrink={
            k: [np.round(pick(m, k), 4).tolist() for m in units]
            for k in ("gap", "off", "drift")
        },  # fmt: skip
        errors=[three(pick(m, "error")) for m in units],
        limit=three(pick(0, "error")),
        ridge={
            k: [[round(r["error"], 3) for r in pick(m, k)] for m in units]
            for k in ("ridge_before", "ridge_after")
        },  # fmt: skip
        ridge_tangent=[round(r["error"], 3) for r in pick(0, "ridge_tangent")],
        logs=pack(logs(light)[learn], scale=1000),
        new=dict(
            logs=pack(logs(light)[ask[:1000]], scale=1000),
            depth=pack(depth[ask[:1000]], scale=1000),
        ),  # fmt: skip
        square=square[learn].tolist(),
    )


PAGES = {
    "reef": (
        inputs,
        dict(
            water="The reef from space, and its depth",
            sees="What the kernel sees while the network learns",
            seen="Two trainings of the same network",
            samples="Error against the number of soundings",
        ),
    ),
    "wide": (
        wide,
        dict(
            angle="Two kernels made of random units",
            curve="A network and its kernel along one line of colours",
            shrink="What gets smaller with the width",
            widths="Errors in squares that nobody saw",
        ),
    ),
}

if __name__ == "__main__":
    for name, (data, figures) in PAGES.items():
        write(HERE, name, figures, data())
