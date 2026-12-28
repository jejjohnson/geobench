"""Score the maps behind a bench of the browser, and write what its page shows.

The DVC stage ``browser_bench@<bench>`` runs this on the maps the scenario saved. No
method runs again.
"""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.browser import fills
from geobench.core import record
from geobench.core.fields import FilledMaps, read_filled


REPOSITORY = Path(__file__).resolve().parent.parent
BENCHES = REPOSITORY / "configs" / "browser" / "benches"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
PREDICTIONS = REPOSITORY / "results" / "predictions" / "kb"
METRICS = REPOSITORY / "results" / "metrics" / "browser"
DATA = REPOSITORY / "docs" / "apps" / "browser" / "data"

app = cyclopts.App(help="Score a bench of the browser from its saved maps.")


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

    @functools.cache
    def read(variant: str) -> FilledMaps:
        return read_filled(PREDICTIONS / entry["scenario"] / f"{variant}.nc")

    metrics = fills.score_bench(entry, scenario, read)
    record.write_metrics(METRICS / f"{bench}.json", metrics)
    folder = DATA / bench
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, content in fills.bench_maps(entry, read).items():
        text = json.dumps(content, separators=(",", ":"), allow_nan=False)
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
        logger.info(f"{name}.json: {len(text) / 1000:.0f} KB")
    main = entry["parts"][0]["id"]
    for result in entry["results"]:
        error = metrics[f"{result['id']}.{main}.rmse"]
        logger.info(f"{result['id']}: {error:.3f} {entry['score']['unit']}")


if __name__ == "__main__":
    app()
