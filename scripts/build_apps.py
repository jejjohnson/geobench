"""Copy the apps of ``docs/apps/`` into the built site.

Each folder of ``docs/apps/`` is an app: plain files that open at ``<site>/apps/<name>/``.
MyST builds pages and leaves such files alone, so ``pixi run docs`` runs this after it.
``shared/`` holds the drawing code and the fonts that the apps load.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cyclopts
from loguru import logger


REPOSITORY = Path(__file__).resolve().parent.parent
APPS = REPOSITORY / "docs" / "apps"
SITE = REPOSITORY / "_build" / "html"
# what DVC and MyST read, and a reader of the site does not
LEFT_OUT = shutil.ignore_patterns("*.dvc", ".gitignore", "*.md")

app = cyclopts.App(help="Copy the apps into the built site.")


@app.default
def build(apps: Path = APPS, site: Path = SITE) -> None:
    """Copy every folder of ``apps`` to ``<site>/apps/``, replacing the last copy.

    Args:
        apps: The folder with a folder per app.
        site: The built site.

    Raises:
        FileNotFoundError: If the site was not built.
    """
    if not (site / "index.html").is_file():
        raise FileNotFoundError(f"no site in {site}: run `myst build --html` first")
    target = site / "apps"
    shutil.rmtree(target, ignore_errors=True)
    for folder in sorted(path for path in apps.iterdir() if path.is_dir()):
        shutil.copytree(folder, target / folder.name, ignore=LEFT_OUT)
        logger.info(f"{folder.name}: copied to {target / folder.name}")


if __name__ == "__main__":
    app()
