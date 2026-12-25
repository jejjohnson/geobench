"""The figures of trend + season + space, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-trend-season-space/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/sums.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/sums.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fit import PLACES
from model import HERE, both, distances, matern, parts, readings


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "start": "The Mediterranean, month by month",
    "build": "Three parts and their sum",
    "diagonal": "Two products, one diagonal",
    "split": "One place, taken apart",
    "leak": "Two names for the same thing",
    "warming": "The warming in every box",
    "future": "Four hidden years",
}
SEED = 11


def pack(values, scale=1):
    """Whole numbers in base64: `values` times `scale`."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return base64.b64encode(whole.astype(np.int16).tobytes()).decode()


def rounded(values, digits):
    return np.round(np.asarray(values, float), digits).tolist()


def open_npz(name):
    with np.load(HERE / "fits" / name) as saved:
        return {key: saved[key] for key in saved.files}


def toy(boxes):
    """A year at five places with settings that are easy to see: the covariance, whitened, and rotated."""
    t = np.arange(12) / 12
    lag = np.abs(t[:, None] - t)
    slow = 0.5 * np.exp(-0.5 * (lag / 15) ** 2) + 9 * np.exp(-2 * np.sin(np.pi * lag) ** 2 / 1.4**2)
    fast, distance = np.exp(-lag / 0.25), distances(boxes)
    S_slow, S_fast = matern(distance, 1500.0)[0], 0.6 * matern(distance, 400.0)[0] + 0.05 * np.eye(5)
    A = np.kron(slow, S_slow) + np.kron(fast, S_fast)
    white = np.kron(np.linalg.inv(np.linalg.cholesky(fast)), np.linalg.inv(np.linalg.cholesky(S_fast)))
    W = np.kron(both(fast, slow)[0][:, ::-1], both(S_fast, S_slow)[0][:, ::-1])
    B, D = white @ A @ white.T, W.T @ A @ W
    assert np.abs(D - np.diag(np.diag(D))).max() < 1e-8 * D.max()
    root = lambda M: np.sign(M) * np.sqrt(np.abs(M) / np.abs(M).max())  # noqa: E731
    return dict(nt=12, ns=5, A=pack(A / A.max(), 99), B=pack(root(B), 99), D=pack(root(np.diag(np.diag(D))), 99))


def figure_data():
    boxes, t, y = readings()
    fit, versions, hidden, leak = (open_npz(f"{name}.npz") for name in ("parts", "draws", "hidden", "leak"))
    s = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    places, months = versions.pop("places"), y[:-48].reshape(-1, 12, y.shape[1]).mean(axis=0)
    usual = np.tile(months, (43, 1))
    # what the kernels look like before they see a reading: twenty years at one place, and the covariance of the lags
    lag = np.arange(240) / 12
    trend, _, season, fast, _ = parts(s, np.abs(lag[:, None] - lag))
    slow = 1 + s["local"] ** 2
    kernels = {"trend": slow * trend, "season": slow * season, "weather": (s["wide"] ** 2 + s["narrow"] ** 2) * fast}
    rng = np.random.default_rng(SEED)
    before = {k: np.linalg.cholesky(K + 1e-8 * np.eye(240)) @ rng.normal(size=240) for k, K in kernels.items()}
    names = ("trend", "season", "weather")
    warm = pd.read_csv(HERE / "fits/warming.csv")
    return dict(
        lon=rounded(boxes["lon"], 1), lat=rounded(boxes["lat"], 1), places=places.tolist(), names=list(PLACES),
        sea=base64.b64encode(np.round((y - 7) * 10).astype(np.uint8).tobytes()).decode(),  # tenths of a degree above 7 °C
        prior={k: rounded(v, 2) for k, v in before.items()}, kernels={k: rounded(K[0, :48], 4) for k, K in kernels.items()},
        toy=toy(boxes.iloc[places]),
        split=[dict(mean=float(y[:, k].mean()), y=pack(y[:, k], 100), **{n: pack(fit[n][:, k], 100) for n in names}, **{f"{n}_sd": pack(fit[f"{n}_sd"][:, k], 100) for n in names},
            draws={n: [pack(one, 100) for one in versions[n][:, :, i]] for n in names}) for i, k in enumerate(places)],
        leak={k: rounded(v, 3) for k, v in leak.items()},
        warming={k: rounded(warm[k], 3) for k in ("gp", "gp_sd", "line", "line_sd")},
        future=[dict(seen=rounded((y - usual)[-168:, k], 2), **{n: rounded(hidden[n][:, k] - months[np.arange(48) % 12, k], 2) for n in ("gp", "more", "line")}, **{f"{n}_sd": rounded(hidden[f"{n}_sd"][:, k], 2) for n in ("gp", "more", "line")}) for k in places],
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    top = "// The figures of 'gp_sums.md': written by geobench's reports/gp-trend-season-space/draw.py.\n"
    mine = (HERE / "sums.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "sums.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES}, (folder / "sums.mjs").stat().st_size)
