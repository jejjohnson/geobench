"""The figures of a page, written for the page and for the browser of the docs."""

from pathlib import Path

from geobench.tutorials.pages import write_page


REPORTS = Path(__file__).parents[2] / "reports"


def test_write_page_writes_the_same_figures_twice(tmp_path: Path) -> None:
    (tmp_path / "gp-four-forms").symlink_to(REPORTS / "gp-four-forms")
    report = tmp_path / "xev-a-report"
    report.mkdir()
    own = report / "own.js"
    own.write_text("const FIGURES = { one: () => DATA.a };\n")
    bench = tmp_path / "browser" / "a-bench"
    sizes = write_page(
        report, "own", "xev_own.md", bench, {"one": "One"}, {"a": 2}, drawing=[own]
    )
    assert set(sizes) == {"own.mjs", "one.html"}
    module = (report / "html/own/own.mjs").read_text(encoding="utf-8")
    assert '{"a":2}' in module and "one: () => DATA.a" in module
    for file in sizes:
        assert (bench / file).read_text() == (report / "html/own" / file).read_text()
