"""Score the maps a scenario saved with the diagnostics its scores file lists.

The DVC stage ``kb_scores@<scenario>`` runs this in the ``geostack`` environment, which
has diagnostix. The method does not run again, and nothing here changes a verdict.
"""

from __future__ import annotations

from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.core import record
from geobench.core.fields import ForecastMaps, read_fields
from geobench.scores import fronts


REPOSITORY = Path(__file__).resolve().parent.parent
SCORES = REPOSITORY / "configs" / "scores"
PREDICTIONS = REPOSITORY / "results" / "predictions" / "kb"
METRICS = REPOSITORY / "results" / "metrics" / "diagnostics"

app = cyclopts.App(help="Score the maps a scenario saved.")


def diagnose_variant(fields: ForecastMaps, diagnostics: dict) -> dict[str, float]:
    """The diagnostics of the method and, as ``baseline_…``, of its rival, over all the
    maps and in each held-out part."""
    settings = {
        "quantile": diagnostics["sharpness_ratio"]["quantile"],
        "edges_km": diagnostics["error_by_scale"]["edges_km"],
    }
    parts = {"": slice(None)}
    parts |= {
        f"_split_{split}": fields.splits == split
        for split in sorted(set(fields.splits.tolist()))
    }
    found = {}
    for prefix, maps in (("", fields.prediction), ("baseline_", fields.rival)):
        for suffix, chosen in parts.items():
            values = fronts.diagnose(
                maps[chosen],
                fields.reference[chosen],
                fields.latitudes,
                fields.longitudes,
                **settings,
            )
            found |= {f"{prefix}{name}{suffix}": v for name, v in values.items()}
    return found


@app.default
def score(scenario: str) -> None:
    """Write ``results/metrics/diagnostics/<scenario>.json``.

    Args:
        scenario: The scenario's id, the name of its file in ``configs/scores``.

    Raises:
        ValueError: If a variant's maps have a gap.
    """
    entry = yaml.safe_load((SCORES / f"{scenario}.yaml").read_text())
    metrics: dict[str, float] = {}
    for variant in entry["variants"]:
        fields = read_fields(PREDICTIONS / scenario / f"{variant}.nc")
        try:
            found = diagnose_variant(fields, entry["diagnostics"])
        except ValueError as error:
            raise ValueError(f"{scenario}, {variant}: {error}") from error
        metrics |= {f"{variant}.{name}": value for name, value in found.items()}
        logger.info(
            f"{variant}: front {found['front_displacement']:.0f} km from its place "
            f"(rival {found['baseline_front_displacement']:.0f}), sharpness "
            f"{found['sharpness_ratio']:.2f} (rival "
            f"{found['baseline_sharpness_ratio']:.2f})"
        )
    record.write_metrics(METRICS / f"{scenario}.json", metrics)


if __name__ == "__main__":
    app()
