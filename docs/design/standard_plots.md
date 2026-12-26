---
title: "The standard plots of a report"
short_title: "Standard plots"
label: "design-standard-plots"
date: "2026-12-24"
---

A report on the bench starts from the same plots as every other report on that kind of data, so that two reports can be read side by side.
There are 21 of them, chosen on 24 December 2026 (the fitted curve was added on the 26th), and each is a function in `geobench.figures.standard` that takes arrays and a matplotlib axis.
A report may add others. It should not leave one of these out without saying why.

## Which plots for which data

| Data | Question | Plot | Function |
| --- | --- | --- | --- |
| any method | Do the intervals hold as much truth as they say? | calibration curve, as a difference | `scores.calibration_curve` |
| 1D series | How does it change, and what is missing? | series with its gaps | `series.series_with_gaps` |
| 1D series | What does the method make of the record? | curve fitted to every reading, with its band | `series.curve_with_band` |
| 1D series | How sure is the forecast? | forecast with its 50 % and 90 % bands | `series.forecast_with_bands` |
| 1D series | How far ahead is it useful? | score and share inside by lead time | `series.scores_by_lead` |
| 1D series | When do the bands fail? | coverage through time | `series.coverage_series` |
| 2D map | What does the field look like? | field map; sea surface height gets its contours | `maps.field_map`, `maps.height_map` |
| 2D map | Where can we trust the map? | prediction and its spread | `maps.prediction_and_spread` |
| 2D map | Where do two maps differ? | difference, signed and by size | `maps.difference_maps` |
| 2D map | Which scales does the map hold? | wavenumber spectrum | `spectra.spectrum_lines`, `spectra.scale_axis`, `spectra.add_slope` |
| space-time field | Does the feature move? | Hovmöller diagram | `series.hovmoller`, `series.add_speed_line` |
| space-time field | Where does it fail? | error map | `maps.field_map` of `rmse_by_cell` |
| space-time field | At which sizes and periods is it right? | space-time score | `spectra.space_time_limits`, `spectra.space_time_scores` |
| space-time field | Where do the bands fail? | coverage map | `maps.coverage_map` |
| profile | What is below the surface? | depth section | `profiles.depth_section` |
| profile | Which water is it? | temperature-salinity diagram | `profiles.ts_diagram` |
| profile, plume | Does it match what was observed? | predicted against observed | `scores.density_scatter` |
| profile | At which depth is it wrong, and does it know? | error by depth | `profiles.error_by_depth` |
| plume | Where are the emitters, and how big? | source map | `maps.source_map` |
| plume | Do a few sources dominate? | share from the largest sources | `scores.exceedance` |
| plume | How many are caught, at what cost? | hits against false alarms, and precision | `scores.roc_and_precision` |

The same table is in the code as `geobench.figures.standard.DEFAULTS`.
The Taylor diagram is left out on purpose: it packs three scores into one point, and says nothing about where or at what scale a method fails.

## The rules they share

- A variable always looks the same. Its colours, its unit and its kind of scale are set once, in `style.VARIABLES`.
- Every plot has major and minor grid lines. Over a map they are half-transparent.
- Observations are black. A method keeps its colour through a report.
- Predictions are drawn smooth (`field_map` does so by default). Observations and scores with empty cells keep their cells (`smooth=False`), and their gaps stay grey.
- A difference is red and blue when its sign matters, and red from zero when only its size does.
- Red is overconfident and blue is too cautious wherever an uncertainty is judged.
- The band of a forecast holds new readings. The band of a fitted curve says what it holds: one of the curve itself is narrower, and most readings may lie outside it.
- A small panel follows the same standard as a single map, and compared panels share a scale.

## Where the numbers come from

The functions draw, and compute only what the drawing itself shows or writes (a running mean, the contour where a score is one half, the RMSE in the corner of a scatter, the area under a curve).
Everything else is computed before: spectra, CRPS and hit rates by diagnostix (`isotropic_spectrum`, `psd_score_2d`, `crps_gaussian`, `roc`), and three scores by `geobench.scores.calibration`:

- `share_inside`, how much truth the central intervals hold,
- `rmse_by_cell`, the error in each cell of a map,
- `scores_by_layer`, the true error, the stated error and the share inside for each layer of a profile.

The range that chance alone gives, the grey band of the calibration and coverage plots, is an argument.
Neighbouring points and days are alike, so a binomial range is far too narrow. We let fields (or series) drawn from the method take the place of the truth, one at a time, and give the plot the range of their scores.

## An example

```python
import numpy as np

from geobench.figures.standard import maps, style
from geobench.scores.calibration import rmse_by_cell

style.use_style()
errors = rmse_by_cell(longitudes, latitudes, predicted - observed, lon_edges, lat_edges)

figure, ax = style.new_figure(height=4.8)
maps.field_map(ax, lon_centres, lat_centres, errors, "error", smooth=False, unit="°C")
figure.savefig("error_map.png")
```
