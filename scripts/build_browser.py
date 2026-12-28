"""Write the records of the browser into the built site.

``pixi run docs`` runs this after ``scripts/build_apps.py`` has copied the app. The page
reads the file as ``records.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.browser.records import read_records


REPOSITORY = Path(__file__).resolve().parent.parent
CONFIGS = REPOSITORY / "configs" / "browser"
METRICS = REPOSITORY / "results" / "metrics" / "browser"
APP = REPOSITORY / "_build" / "html" / "apps" / "browser"

app = cyclopts.App(help="Write the browser's records into the built site.")


@app.default
def build(out: Path = APP) -> None:
    """Write ``records.json``, and say which plots will miss their data.

    Args:
        out: The folder of the built app.

    Raises:
        FileNotFoundError: If the app was not copied there.
    """
    if not (out / "index.html").is_file():
        raise FileNotFoundError(f"no app in {out}: run scripts/build_apps.py first")
    records = read_records(CONFIGS, METRICS)
    waiting = yaml.safe_load((CONFIGS / "not_shown.yaml").read_text(encoding="utf-8"))
    records["waiting"] = {kind: len(names) for kind, names in waiting.items()}
    text = json.dumps(records, ensure_ascii=False, allow_nan=False)
    (out / "records.json").write_text(text, encoding="utf-8")
    logger.info(f"records.json: {len(text) / 1000:.0f} KB")
    for bench in records["benches"]:
        if bench.get("plots") and not (out / "data" / bench["id"]).is_dir():
            logger.warning(f"{bench['id']}: no data for its plots, run `dvc pull`")


if __name__ == "__main__":
    app()
