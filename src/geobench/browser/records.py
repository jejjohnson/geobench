"""The records of the browser, checked and joined with the scores that DVC wrote."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml


FOLDERS = ("problems", "datasets", "models", "benches")
# The questions a bench's plots answer. `curves` and `steady` are ours, and a
# bench may leave them out.
QUESTIONS = ("right", "where", "range", "blind")
_NAME = re.compile(r"\{([a-z][\w.]*)(?::([^{}]+))?\}")


def filled(entry: Any, metrics: Mapping[str, float]) -> Any:
    """An entry with every ``{metric:format}`` in its texts replaced by the number.

    Raises:
        KeyError: If a text names a metric that is not there.

    Examples:
        >>> filled({"text": "off by {line.rmse:.1f} °C"}, {"line.rmse": 1.066})
        {'text': 'off by 1.1 °C'}
    """
    if isinstance(entry, dict):
        return {key: filled(value, metrics) for key, value in entry.items()}
    if isinstance(entry, list):
        return [filled(value, metrics) for value in entry]
    if isinstance(entry, str):
        return _NAME.sub(lambda m: format(metrics[m[1]], m[2] or ".2f"), entry)
    return entry


def read_records(configs: Path, metrics: Path) -> dict[str, Any]:
    """Everything the browser shows, as one dict for JSON.

    Args:
        configs: The folder with the records, ``configs/browser``.
        metrics: The folder with a file of scores per bench,
            ``results/metrics/browser``.

    Returns:
        ``categories``, and ``problems``, ``datasets``, ``models`` and ``benches``. A
        problem holds what its category says of it, and a bench that ran its
        ``metrics``.

    Raises:
        ValueError: If a record is named otherwise than its file, or names a record that
            does not exist.
        FileNotFoundError: If a bench has results and no scores.
    """
    read = _read_yaml(configs / "categories.yaml")
    records = {folder: list(_read_folder(configs / folder)) for folder in FOLDERS}
    for bench in records["benches"]:
        bench["metrics"] = _scores_of(bench, metrics)
    of_bench = {bench["id"]: bench["metrics"] for bench in records["benches"]}
    records["benches"] = [
        filled(bench, bench["metrics"]) for bench in records["benches"]
    ]

    rule = _read_yaml(configs / "plots.yaml")
    pages = {page["id"]: page for page in records["problems"]}
    problems = []
    for category in read:
        for kind in category.pop("kinds"):
            page = pages.pop(kind["id"], {})
            page = filled(page, of_bench.get(page.get("example", ""), {}))
            kind |= {"category": category["id"], "page": bool(page)}
            kind["plots"] = plots_of(rule, kind["id"])
            problems.append(kind | page)
    if pages:
        raise ValueError(f"problems that no category lists: {', '.join(pages)}")
    records["problems"] = problems
    _check_links(records)
    return {"categories": read, **records}


def plots_of(rule: Mapping[str, Any], problem: str) -> dict[str, list[str]]:
    """What the plots of every bench of a problem show, by the question they answer.

    Args:
        rule: ``configs/browser/plots.yaml``: ``plots`` says what each one shows, and
            ``problems`` which ones each problem asks for.
        problem: The problem's id.

    Examples:
        >>> rule = {"plots": {"map": {"what": "a map"}}, "problems": {"p": {}}}
        >>> rule["problems"]["p"] = {"right": ["map"], "range": []}
        >>> plots_of(rule, "p")
        {'right': ['a map'], 'range': []}
    """
    return {
        question: [rule["plots"][name]["what"] for name in names]
        for question, names in rule["problems"][problem].items()
    }


def departures(bench: Mapping[str, Any], rule: Mapping[str, Any]) -> list[str]:
    """The plots that a bench's problem asks for and its page does not draw.

    A question that the bench answers with ``none``, and its reason, is no departure.

    Examples:
        >>> rule = {"problems": {"p": {"right": ["map"], "range": ["curve"]}}}
        >>> plots = {"right": {"plot": "lines"}, "range": {"none": "no range"}}
        >>> departures({"id": "b", "problem": "p", "plots": plots}, rule)
        ['b: right: map']
    """
    lines = []
    for question, names in rule["problems"][bench["problem"]].items():
        answer = bench["plots"][question]
        if "none" in answer:
            continue
        drawn = answer["plot"]
        drawn = [drawn] if isinstance(drawn, str) else drawn
        lines += [f"{bench['id']}: {question}: {n}" for n in names if n not in drawn]
    return lines


def _read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _read_folder(folder: Path) -> Iterator[dict[str, Any]]:
    for path in sorted(folder.glob("*.yaml")):
        entry = _read_yaml(path)
        if entry["id"] != path.stem:
            raise ValueError(f"{path.name} holds the record {entry['id']}")
        yield entry


def _scores_of(bench: Mapping[str, Any], metrics: Path) -> dict[str, float]:
    if not bench.get("results"):
        return {}
    path = metrics / f"{bench['id']}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no {path}: add {bench['id']} to the stage browser_bench and run it"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _check_links(records: Mapping[str, Any]) -> None:
    known = {folder: {entry["id"] for entry in records[folder]} for folder in FOLDERS}
    links = [
        (problem["id"], "benches", problem["example"])
        for problem in records["problems"]
        if problem["page"]
    ]
    for bench in records["benches"]:
        links += [
            (bench["id"], "problems", bench["problem"]),
            (bench["id"], "datasets", bench["dataset"]),
            (bench["id"], "models", bench["rival"]),
        ]
        links += [
            (bench["id"], "models", result["model"])
            for result in bench.get("results", [])
        ]
    for source, folder, target in links:
        if target not in known[folder]:
            raise ValueError(f"{source} names {target}, which is not in {folder}/")


def missing(
    records: Mapping[str, Any],
    present: Mapping[str, set[str]],
    waiting: Mapping[str, list[str]],
) -> list[str]:
    """What the repository holds and the browser does not say, one line for each.

    Args:
        records: What `read_records` returns.
        present: The ids of the repository's ``scenarios``, ``reports`` and ``records``.
        waiting: Those that are known to have no page yet, under the same names. A name
            in it that has a page, or that is gone, is a line too: the list has to
            shrink.

    Examples:
        >>> missing({"benches": [], "datasets": []}, {"reports": {"gp-new"}}, {})
        ['reports: gp-new is not in the browser']
    """
    shown = {
        "scenarios": {b["scenario"] for b in records["benches"] if "scenario" in b},
        "reports": {b["report"] for b in records["benches"] if "report" in b},
        "records": {name for d in records["datasets"] for name in d["records"]},
    }
    lines = []
    for kind, names in present.items():
        listed = set(waiting.get(kind, []))
        lines += [
            f"{kind}: {name} is not in the browser"
            for name in sorted(names - shown[kind] - listed)
        ]
        lines += [
            f"{kind}: {name} is in the browser now, or gone: take it off the list"
            for name in sorted(listed & shown[kind] | listed - names)
        ]
    return lines
