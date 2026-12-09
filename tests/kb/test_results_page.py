"""The results page's tables are what the committed metrics files give."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


def test_the_results_tables_are_current():
    script = REPOSITORY / "scripts" / "results_tables.py"
    done = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
