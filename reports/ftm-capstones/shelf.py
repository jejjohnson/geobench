"""Where the chapter's files are, and how its numbers are written."""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")
