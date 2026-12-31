"""Score what the methods of a bench answered, and write what its page shows.

The DVC stage ``browser_bench@<bench>`` runs this on what the scenario
saved. No method runs again.
"""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.browser import alarms, estimates, fills, gaps, sections, whole_maps
from geobench.core import record
from geobench.core.fields import (
    AlarmedSeries,
    EstimatedReadings,
    FilledSeries,
    read_columns,
    read_filled,
    read_sections,
)


REPOSITORY = Path(__file__).resolve().parent.parent
BENCHES = REPOSITORY / "configs" / "browser" / "benches"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
PREDICTIONS = REPOSITORY / "results" / "predictions" / "kb"
METRICS = REPOSITORY / "results" / "metrics" / "browser"
DATA = REPOSITORY / "docs" / "apps" / "browser" / "data"

app = cyclopts.App(help="Score a bench of the browser from what its scenario saved.")


@app.default
def score(bench: str) -> None:
    """Write ``results/metrics/browser/<bench>.json`` and the data of the bench's page.

    Args:
        bench: The bench's id, the name of its file in ``configs/browser/benches``.
    """
    entry = yaml.safe_load((BENCHES / f"{bench}.yaml").read_text(encoding="utf-8"))
    scenario = yaml.safe_load(
        (SCENARIOS / f"{entry['scenario']}.yaml").read_text(encoding="utf-8")
    )

    folder = PREDICTIONS / entry["scenario"]
    if scenario["runner"] == "series_gaps":
        read = functools.cache(
            lambda name: read_columns(folder / f"{name}.nc", FilledSeries)
        )
        metrics = gaps.score_gaps(entry, scenario, read)
        files = gaps.gap_files(entry, scenario, read)
    elif scenario["runner"] == "float_salinity":
        read = functools.cache(
            lambda name: read_columns(folder / f"{name}.nc", EstimatedReadings)
        )
        metrics = estimates.score_estimates(entry, scenario, read)
        files = estimates.profile_files(entry, scenario, read)
    elif scenario["runner"] in ("sea_noise", "sea_visits"):
        read = functools.cache(lambda name: read_sections(folder / f"{name}.nc"))
        metrics = sections.score_sections(entry, read)
        files = sections.section_files(entry, read)
    elif scenario["runner"] == "river_rise":
        read = functools.cache(
            lambda name: read_columns(folder / f"{name}.nc", AlarmedSeries)
        )
        metrics = alarms.score_alarms(entry, scenario, read)
        files = alarms.alarm_files(entry, scenario, read)
    else:
        read = functools.cache(lambda name: read_filled(folder / f"{name}.nc"))
        metrics = fills.score_bench(entry, scenario, read)
        metrics |= whole_maps.score_whole_maps(entry, read)
        files = fills.bench_maps(entry, read)
        files["spectrum"] = whole_maps.spectrum_file(entry, read)
    record.write_metrics(METRICS / f"{bench}.json", metrics)
    folder = DATA / bench
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, content in files.items():
        text = json.dumps(content, separators=(",", ":"), allow_nan=False)
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
        logger.info(f"{name}.json: {len(text) / 1000:.0f} KB")
    main = f"{entry['parts'][0]['id']}.{entry['score']['name'].lower()}"
    for result in entry["results"]:
        error = metrics[f"{result['id']}.{main}"]
        logger.info(f"{result['id']}: {error:.3f} {entry['score']['unit']}")


if __name__ == "__main__":
    app()
