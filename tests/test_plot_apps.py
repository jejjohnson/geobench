"""The two apps of standard plots show the plots that ``plots.yaml`` lists."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import yaml

from geobench.figures.standard import DEFAULTS, EXTRAS


APPS = Path(__file__).resolve().parent.parent / "docs" / "apps"
PLOTS = yaml.safe_load((APPS / "plots" / "plots.yaml").read_text(encoding="utf-8"))


def _ids(app: str, pattern: str) -> list[str]:
    return re.findall(pattern, (APPS / app / "index.html").read_text(encoding="utf-8"))


def test_the_interactive_page_has_a_section_for_every_plot():
    sections = _ids("plots", r'<section id="([\w-]+)"[^>]* data-plot="\1"')
    assert sections == list(PLOTS)


def test_every_plot_has_a_function_that_draws_it():
    code = "".join(p.read_text(encoding="utf-8") for p in APPS.glob("plots/plots/*.js"))
    drawn = set(re.findall(r'PLOTS(?:\.|\[")([\w-]+)(?:"\])?\s*=', code))
    assert set(PLOTS) <= drawn


def test_the_static_page_has_a_picture_of_every_plot():
    articles = _ids(
        "plots-static", r'<article id="([\w-]+)">[^§]*?<img src="pictures/\1\.webp"'
    )
    assert sorted(articles) == sorted(PLOTS)


def test_the_listed_functions_are_the_standard_ones():
    listed = set()
    for name in {name for names in PLOTS.values() for name in names or []}:
        module, function = name.split(".")
        home = importlib.import_module(f"geobench.figures.standard.{module}")
        listed.add(getattr(home, function))
    standard = {
        function
        for group in (*DEFAULTS.values(), *EXTRAS.values())
        for functions in group.values()
        for function in functions
    }
    assert listed == standard
