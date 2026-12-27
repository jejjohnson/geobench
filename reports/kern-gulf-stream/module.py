"""Puts the figures of a kernel tutorial together: the tools of other reports, this report's drawing code, and its numbers.

Every report of the kernel series imports it. The small tools that draw a slider, a plot or a legend, and the styles, are the
GP introduction's (`../gp-four-forms/start.js` and `start.css`), a few more come from the GP reports in `BORROWED`, and
`kern.js` here holds what the kernel pages share.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
REPORTS = HERE.parent
INTRO = REPORTS / "gp-four-forms"
BORROWED = {
    REPORTS / "gp-every-unknown/unknowns.js": ("dotted",),
    REPORTS / "gp-three-approximations/approx.js": ("backward",),
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    REPORTS / "gp-two-coasts/graph.js": ("mix", "onTheme", "scale"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}


def pack(values, kind=np.int16):
    """Whole numbers as base64, for `unpack(s, Int16Array)` in the browser."""
    values = np.round(np.asarray(values, float))
    assert np.iinfo(kind).min <= values.min() and values.max() <= np.iinfo(kind).max, "a number doesn't fit"
    return base64.b64encode(values.astype(kind).tobytes()).decode()


def source(folder, name, shared=()):
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {n}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for n in names)
    solver = "\n".join(re.search(rf"^(?:const|function) {n}\b.*$", intro, re.M)[0] for n in ("cholesky", "forward", "normals"))
    top = f"// The figures of 'kern_{name}.md': written by geobench's reports/{folder.name}/draw.py.\nconst DATA = JSON.parse(`__DATA__`);"
    mine = [(HERE / "kern.js").read_text(encoding="utf-8"), *(file.read_text(encoding="utf-8") for file in shared), (folder / f"{name}.js").read_text(encoding="utf-8")]
    return "\n".join([top, palette, tools, borrowed, solver, *mine, intro[intro.index("export default") :]])


def write(folder, name, figures, data, shared=()):
    """`html/<figure>.html`, one figure a file, and `html/<name>.mjs`, the module that kernellib's page loads. `shared` are more files of drawing code."""
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source(folder, name, shared).replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    out = folder / "html"
    out.mkdir(exist_ok=True)
    (out / f"{name}.mjs").write_text(module, encoding="utf-8")
    for figure, title in figures.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", figure], ["alt", title]]))
        (out / f"{figure}.html").write_text(page, encoding="utf-8")
    print({figure: (out / f"{figure}.html").stat().st_size for figure in figures})
