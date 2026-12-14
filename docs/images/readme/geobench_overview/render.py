"""Render the GeoBench overview figure from its HTML source to 2x PNGs.

``geobench_overview.html`` is the editable source; the light and dark PNGs
next to it, ``geobench_overview-<theme>.png``, are what the README embeds.
Re-run after editing the HTML, from the repo root, in the pixi environment that
holds Playwright and Chromium's libraries::

    pixi run -e figures readme-figure

Set ``CHROMIUM_PATH`` to use another Chromium build than Playwright's own.
"""

from __future__ import annotations

import os
from pathlib import Path

from cyclopts import App
from loguru import logger
from playwright.sync_api import Browser, Playwright, sync_playwright


HERE = Path(__file__).resolve().parent
app = App(help="Render the HTML schematics in this folder to PNG.")


def _launch(p: Playwright) -> Browser:
    path = os.environ.get("CHROMIUM_PATH")
    if path:
        return p.chromium.launch(executable_path=path)
    return p.chromium.launch()


@app.default
def render(*names: str) -> None:
    """Screenshot each source's ``#diagram`` element into ``<stem>-<theme>.png``.

    Args:
        names: HTML file names in this folder; none renders every one that
            does not start with an underscore.
    """
    files = [HERE / n for n in names] or sorted(HERE.glob("[!_]*.html"))
    with sync_playwright() as p:
        browser = _launch(p)
        page = browser.new_page(
            device_scale_factor=2, viewport={"width": 1800, "height": 1400}
        )
        for src in files:
            for theme in ("light", "dark"):
                page.goto(f"{src.as_uri()}?theme={theme}")
                page.wait_for_function("document.body.dataset.ready === '1'")
                out = src.with_name(f"{src.stem}-{theme}.png")
                page.locator("#diagram").screenshot(path=str(out), omit_background=True)
                logger.info("{} -> {}", src.name, out.name)
        browser.close()


if __name__ == "__main__":
    app()
