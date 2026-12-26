"""The standard plots of the bench: the default ones for each kind of data, as functions
that take arrays and an axis, and share one style.

`DEFAULTS` says which plots a report on each kind of data starts from.
"""

from __future__ import annotations

from collections.abc import Callable

from geobench.figures.standard import maps, profiles, scores, series, spectra


# The functions of each default plot, by kind of data and by the name of its question.
DEFAULTS: dict[str, dict[str, tuple[Callable, ...]]] = {
    "any": {"calibration-curve": (scores.calibration_curve,)},
    "series": {
        "gappy-series": (series.series_with_gaps,),
        "fitted-curve": (series.curve_with_band,),
        "forecast-band": (series.forecast_with_bands,),
        "scores-by-lead": (series.scores_by_lead,),
        "coverage-series": (series.coverage_series,),
    },
    "map": {
        "field-map": (maps.field_map, maps.height_map),
        "mean-and-spread": (maps.prediction_and_spread,),
        "difference-maps": (maps.difference_maps,),
        "wavenumber-spectrum": (
            spectra.spectrum_lines,
            spectra.scale_axis,
            spectra.add_slope,
        ),
    },
    "space-time field": {
        "hovmoller": (series.hovmoller, series.add_speed_line),
        "error-map": (maps.field_map,),
        "space-time-score": (spectra.space_time_limits, spectra.space_time_scores),
        "coverage-map": (maps.coverage_map,),
    },
    "profile": {
        "depth-section": (profiles.depth_section,),
        "ts-diagram": (profiles.ts_diagram,),
        "density-scatter": (scores.density_scatter,),
        "error-by-depth": (profiles.error_by_depth,),
    },
    "plume": {
        "source-map": (maps.source_map,),
        "exceedance": (scores.exceedance,),
        "roc": (scores.roc_and_precision,),
        "density-scatter": (scores.density_scatter,),
    },
}
