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

(design-plots-by-problem)=
## Which plots for which problem

The kind of data decides how a plot is drawn: the table above. It does not say which plots a page needs.
That depends on the problem. A hole in a cloudy temperature map and a forecast of the same temperatures are both maps, but only the forecast needs a plot of the score by days ahead.
So the page of every problem in the [browser](../apps/browser.md) answers four questions, and the problem decides which plots answer them (agreed on 29 December 2026):

```
              does the answer      where is the        is the range       what can't the
              look right?          main score lost?    honest?            main score see?
              ───────────────      ────────────────    ─────────────      ───────────────
 a hole       the filled map       a map of the        a calibration      is the front in
 in a map     beside the truth     error               curve              the right place?
```

| Problem | Does the answer look right? | Where is the main score lost? | Is the range honest? | What can't the main score see? |
| --- | --- | --- | --- | --- |
| A gap in a record | `filled-gap` | `error-by-distance` | `calibration`, `coverage-by-split` | `possible-paths` |
| A hole in a map | `fill-maps` | `error-map` | `calibration` | `front-position`, `wavenumber-spectrum` |
| Spatial mapping | `mean-and-spread`, `predicted-against-read` | `error-by-nearest` | `calibration` | `error-map`, `wavenumber-spectrum` |
| One quantity from another | `estimated-section`, `predicted-against-read` | `error-by-depth` | `inside-by-depth` | `ts-diagram` |
| Instrument to instrument | `two-instrument-scene` | `predicted-against-read`, `score-by-group` | `calibration` | `wavenumber-spectrum` |
| Parameters and trends | `filled-gap` | `score-by-group` | `calibration` | `posterior-pair` |
| Extreme values | `maxima-against-driver` | `score-by-group` | `calibration` | `tail-calibration` |
| Detection | `flagged-record` | `hits-and-precision` | none | `hits-and-precision` |
| Data assimilation | `possible-places` | `score-by-lead` | `calibration` | `possible-tracks` |
| Short-range | `forecast-band` | `score-by-lead` | `calibration`, `coverage-by-split` | `score-by-lead` |
| Medium-range | `hovmoller` | `score-by-lead` | `calibration` | `hovmoller` |

A bench that cannot draw one of its plots says why in its record, for example because no method gives a range. It may add plots that its own story needs.
The main score and what it cannot see each have a plot, and a plot that shows neither a score nor a blind spot does not belong in this table.
A score by lead time of a gap counts the days to the nearest reading. Detection has no plot of a range, because a suspicion is not a probability.

The plots by name, with the plot of the [plot standards](../apps/plots.md) that each is drawn as:

| Name | What it shows | Standard plot |
| --- | --- | --- |
| `filled-gap` | The gap with its answer, its range and what was read | `filled-gap` |
| `error-by-distance` | The error by days to the nearest reading | `scores-by-lead` |
| `calibration` | A calibration curve | `calibration-curve` |
| `coverage-by-split` | The share inside the range through time | `coverage-series` |
| `possible-paths` | A few possible paths across the gap, with the peaks that their mean loses | `possible-futures` |
| `fill-maps` | What was seen, the answer, the truth and the simple rival, side by side | `compare-maps` |
| `error-map` | A map of the error | `error-maps` |
| `front-position` | How far the front moved, against how sharp it stayed | to be drawn |
| `wavenumber-spectrum` | A wavenumber spectrum of the whole maps | `wavenumber-spectrum` |
| `mean-and-spread` | The map and its spread, with the hidden readings as dots | `mean-and-spread` |
| `predicted-against-read` | Predicted against read | `density-scatter` |
| `error-by-nearest` | The error by distance to the nearest reading | `error-by-distance` |
| `estimated-section` | The section over depth and time, as read and as answered | `depth-section` |
| `error-by-depth` | The error by depth | `error-by-depth` |
| `inside-by-depth` | The share inside the range, by depth | `error-by-depth` |
| `ts-diagram` | A temperature-salinity diagram, which shows water that does not exist | `ts-diagram` |
| `two-instrument-scene` | One scene three times: the first instrument, the answer, the second instrument | to be drawn |
| `score-by-group` | The score for each kind of scene, period or decade | `scores-by-region` |
| `posterior-pair` | The two numbers with their range, and the value from the complete record | `posterior-pair` |
| `maxima-against-driver` | The maxima against what drives them, with the hidden years on top | `warming-maxima` |
| `tail-calibration` | Whether the largest ones are as far out as stated | `tail-calibration` |
| `flagged-record` | The record with what was found, missed and flagged wrongly | to be drawn |
| `hits-and-precision` | Hits against false alarms, and the precision | `roc` |
| `possible-places` | The cloud of possible places, the last message and the true place | to be drawn |
| `score-by-lead` | The score by days ahead, against the rival | `scores-by-lead` |
| `possible-tracks` | Some possible paths over the real one | `drifter-paths` |
| `forecast-band` | The forecast with its range | `forecast-band` |
| `hovmoller` | A Hovmöller diagram of the answer and of the truth, with a line at the true speed | `hovmoller` |

`configs/browser/plots.yaml` holds both tables for the code, and `tests/test_browser.py` compares the two and checks every bench against them.

## More plots, for when a report asks their question

These are not defaults: a report adds one when it asks its question. The code lists them as `EXTRAS`.

**Ridge plots** stack one curve for each group, so that a shift shows as a slope down the page.
They suit four to about forty groups with an order, such as decades, seasons, months, lead times or latitudes. For two or three groups, draw the curves over one another.

| Question | Plot | Function |
| --- | --- | --- |
| How does the whole distribution shift from group to group? | ridges, with an earlier period or the stated errors as dashed outlines | `ridges.ridges`, `ridges.add_reference` |
| How does a curve change from row to row? | stacked curves: spectra by latitude, sections by week | `ridges.stacked_curves` |

All ridges share one smoothing width and one height scale. The middle half is darker, the white line is the median, and a curve stops at its lowest and highest value. The axis leaves out the outermost 1 in 5000 of all values, so a record belongs in a plot of extremes.

**Extremes** lie at the edge of the record or beyond it. Read the plots in this order:

| Question | Plot | Function |
| --- | --- | --- |
| Which readings count? | yearly maxima over every reading | `extremes.yearly_maxima` |
| Is this one event or five? | peaks over a threshold, one for each spell | `extremes.peaks_over_threshold` |
| Where does the tail begin? | mean excess and shape against the threshold | `extremes.threshold_choice` |
| Does the law fit? | density over the histogram, and quantiles with their range of chance | `extremes.fit_check` |
| How much does the kind of tail matter? | three laws that part beyond the record | `extremes.tail_types` |
| Is there an upper limit? | the draws of the shape ξ on both sides of zero | `extremes.shape_of_tail` |
| Do the extremes follow the warming? | maxima against what drives them | `extremes.maxima_against_driver` |
| How rare is it now, and how rare was it? | return levels in two climates | `extremes.return_levels_by_climate` |
| Is the design level out of date? | a return level that moves, beside a fixed one | `extremes.moving_return_level` |
| How much more often does it happen? | return periods then and now, over all the fits | `extremes.changed_period` |
| Do the events come at a steady rate? | events so far against a steady rate | `extremes.events_against_rate` |
| Where are they worst, and where are we sure? | return level at each station, and the width of its interval | `extremes.station_levels` |
| Do the stations differ, or is it noise? | estimates in order, over the spread of noise | `extremes.sorted_stations` |

These functions draw. The laws are fitted before, for example with `gev_cost` and `maximum_likelihood` of `geobench.kb.backends.numpy.extremes`, whose `runs_declustering` finds the peak of each spell. An interval is given as `extremes.Estimate(best, low, high)`.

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
