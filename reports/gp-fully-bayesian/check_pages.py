"""Does a tutorial page still show the figures that the saved fits give? One line per figure.

    pixi run python reports/gp-fully-bayesian/check_pages.py moment.html precision.html ...

The pages carry their own copy of the numbers. This reads them out of each page (named after its
figures' folder in `html/`) and compares them with `html/`. Words are not compared. It ends with
exit code 1 if a figure differs or is missing.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from geobench.figures.interactive import read_figure


HERE = Path(__file__).resolve().parent
# `write_figure` keeps a value to 1 part in 4,096 of its range, and thins an outline
PART = 1 / 4096
WORDS = {"title", "note", "line", "alt", "outline", "name", "labels"}


def page_figures(text):
    """The figures with panels, by name: a page packs them the way `read_figure` unpacks."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "page.html"
        copy.write_text(text.replace('id="gb-data">', 'id="data">'), encoding="utf-8")
        return read_figure(copy)


def page_numbers(text):
    """The numbers behind the small charts: the constants D and Q of the page's own script."""
    script = text[re.search(r"const [DQ]=\{", text).start() + 6 :]
    found = {}
    while name := re.match(r",?([DQ])=", script):
        found[name[1]], end = json.JSONDecoder().raw_decode(script[name.end() :])
        script = script[name.end() + end :]
    return found


def numeric(node):
    try:
        return np.asarray(node, float)
    except (TypeError, ValueError):
        return None


def last_digit(values):
    """The smallest step the numbers on a page were rounded to, such as 0.01."""
    return 10.0 ** -max(
        len(repr(float(v)).partition(".")[2]) if v % 1 else 0 for v in np.ravel(values)
    )


def differences(ours, theirs, where="", rounded=False):
    """Where two figures differ, as text; numbers may differ by the rounding of the files."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        keys = (ours.keys() | theirs.keys()) - WORDS
        for key in sorted(keys):
            if ours.get(key) is not None or theirs.get(key) is not None:
                yield from differences(
                    ours.get(key), theirs.get(key), f"{where}.{key}", rounded
                )
        return
    a, b = numeric(ours), numeric(theirs)
    if a is not None and b is not None and a.dtype == b.dtype == float:
        if a.shape != b.shape:
            yield f"{where}: {a.shape} here, {b.shape} on the page"
        elif a.size and not np.array_equal(np.isnan(a), np.isnan(b)):
            yield f"{where}: {np.sum(np.isnan(a) != np.isnan(b))} values missing in one of them"
        elif a.size and not np.isnan(a).all():
            gap, span = np.nanmax(np.abs(a - b)), np.nanmax(b) - np.nanmin(b)
            allowed = PART * span + 1e-5 * np.nanmax(np.abs(b))
            if rounded:  # a tie can round either way
                allowed = max(allowed, 1.001 * last_digit(b))
            if gap > allowed:
                yield f"{where}: up to {gap:.3g} apart, on a range of {span:.3g}"
        return
    if isinstance(ours, list) and isinstance(theirs, list) and len(ours) == len(theirs):
        for k, pair in enumerate(zip(ours, theirs)):
            yield from differences(*pair, f"{where}[{k}]", rounded)
    elif ours != theirs:
        yield f"{where}: {str(ours)[:40]} here, {str(theirs)[:40]} on the page"


def check(path):
    text, folder = path.read_text(encoding="utf-8"), HERE / "html" / path.stem
    figures, numbers = page_figures(text), page_numbers(text)
    charts = set(re.findall(r'<svg[^>]* id="([^"]+)"', text))
    drawn = {file.stem: file for file in folder.glob("*.html")}
    bad = 0
    for name in sorted(figures.keys() | charts | drawn.keys()):
        if name not in drawn or name not in figures.keys() | charts:
            found = [f"only {'on the page' if name not in drawn else 'here'}"]
        elif name in figures:
            found = list(differences(read_figure(drawn[name]), figures[name]))
        else:
            data = (
                drawn[name]
                .read_text(encoding="utf-8")
                .split('id="data">')[1]
                .split("</script>")[0]
            )
            found = list(
                differences(
                    json.loads(data),
                    {k: v for k, v in numbers.items() if v},
                    rounded=True,
                )
            )
        bad += bool(found)
        print(f"{path.stem:12} {name:10} {'; '.join(found) or 'same'}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if sum(check(Path(page)) for page in sys.argv[1:]) else 0)
