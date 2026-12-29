"""The step that copies the apps into the built site."""

from __future__ import annotations

import pytest

from scripts import build_apps


def test_the_apps_are_copied_without_what_only_the_repository_needs(tmp_path):
    apps, site = tmp_path / "apps", tmp_path / "site"
    (apps / "one" / "data").mkdir(parents=True)
    site.mkdir()
    (apps / "one.md").write_text("a page of the site")
    for name in ("index.html", "data/a.json", "data.dvc", ".gitignore"):
        (apps / "one" / name).write_text(name)
    (site / "index.html").touch()
    (site / "apps" / "gone").mkdir(parents=True)
    build_apps.build(apps, site)
    copied = site / "apps"
    files = {str(p.relative_to(copied)) for p in copied.rglob("*") if p.is_file()}
    assert files == {"one/index.html", "one/data/a.json"}
    # an app that was removed does not stay on the site
    assert not (copied / "gone").exists()


def test_a_site_that_was_not_built_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="myst build"):
        build_apps.build(tmp_path, tmp_path / "site")
