# What the bench measured

Moved from the knowledge base's design pages in geostack on 8 Dec 2026.
Each section is one sentence of the knowledge base, run on its scenario in `configs/scenarios/`.

:::{note}
The tables on this page are written from the metrics files in `results/metrics/kb/` and `results/metrics/diagnostics/` by `pixi run results-tables`, and a test fails when they are stale. The prose around them is written by hand (see [the design](#design-bench-results)).
:::

(results-margin)=
:::{important} A win needs a margin
Since December 2026 a method that is scored on several held-out parts of a record (decades, years, stretches, areas) has to beat its rival by a margin: its gain, averaged over the parts, exceeds the gain's standard deviation between them.
Before, any gain passed, and of two copies of one method one passes half the time that way ([the comparison of rules](#results-deciding-rule)).
Eight passes became fails: two on the hottest day at Madrid, two on the depths an Argo float skipped, three on El Niño and the global temperature, and one on the Permian plumes. No error or skill changed.
The Spanish station maps are the exception and keep the rule of any gain, because their parts are map squares that share stations, and in one of a few stations the ratio of two errors explodes.
A variant judged only on something else, such as the extremes it invents, claims no win and needs no margin.
:::

## 1. Estimating a methane flux

The referee is a Gaussian plume from a source of 500 kg/h in a 3 m s⁻¹ wind.
A linear spectrometer turns it into a scene with noise, and the selected plan runs on that scene.
The plan ends in the cross-sectional flux: since geostack #424 selection ranks on declared errors, and the mass enhancement's declared ±50 % is over the tolerance.
Both flux methods are still measured on the baseline over eight draws (the `measure` block), and the knowledge base shows those numbers beside each plan as caveats.
A variant passes when the flux is within 25 % of the truth.

<!-- table: permian_point_source_v1 flux -->
| Variant | Flux error | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| baseline | −17.7 % | pass | pass | the sentence |
| wind estimate 10 % high | −9.5 % | pass | pass | criterion `accuracy` |
| wind estimate 30 % low | −42.4 % | fail | fail | criterion `accuracy` |
| wind estimate 30 % high | +7.0 % | pass | pass | criterion `accuracy` |
| air 15 K colder than assumed | −12.9 % | pass | pass | principle `units_bookkeeping` |
| cloud over the downwind half | −5.3 % | pass | pass | principle `sampling_adequacy` |
| cloud over one side | −64.5 % | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

What the numbers say:

- **The error is a bias, and it comes from the mask.** A threshold keeps pixels well above the noise and cuts the plume's faint edges. Growing the mask by three pixels (`dilate: 3`) brought the mass enhancement's error from −26 % to between −21 % and −13 % over eight noise draws. It has the same sign every time, so averaging does not remove it.
- **A pass can be two errors cancelling.** A wind 30 % too high passes because the mask loses mass; the same error the other way fails. Both variants are kept.
- **The reported interval is wrong in kind.** The plan reports ±24 %, built from declared errors, and treats the mask's bias as if it were noise.
- **Where a transect sits matters more than which method is used.** With two of ten transects on the tips of the mask, the cross-section was −32 % to −25 %. With transects at the middles of ten equal stretches it is −18 % to −6 %.
- **The unit factor is testable only if the referee has its own air.** With truth 15 K colder than the clause assumes, the flux drops about four points on average over eight draws; the formula gives 5.5 %.

## 2. Mapping sea level

The referee is a random field with a known Matérn covariance, sampled along the tracks of four simulated satellites.
With known truth there are two scores.
Skill is the share of the field's variance the map explains.
Calibration is the mean squared error divided by the variance the map states, and is 1 when the error bars are right.

<!-- table: gulf_stream_like_field_v1 map -->
| Variant | Skill | Calibration | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.80 | 1.09 | pass | pass | the sentence |
| length scale assumed twice too long | 0.78 | 4.25 | fail | fail | precondition `prior_covariance_declared` |
| one satellite withheld, scored at its points | 0.77 | 0.93 | pass | pass | principle `sampling_adequacy` |
| 10 % outliers, flagged | 0.80 | 1.10 | pass | pass | clause `select_valid_tracks` |
| 10 % outliers, not flagged | 0.72 | 3.30 | fail | fail | precondition `noise` |
<!-- end table -->

What the numbers say:

- **A wrong covariance barely changes the map and ruins its error bars.** Skill alone would call the first two rows equally good; the second understates its errors fourfold.
- **One map cannot test calibration.** Errors in neighbouring cells move together, so a single draw scatters from 0.82 to 1.11 with exact error bars. The scores are averaged over four draws.
- **The filter clause earns its place.** Unflagged outliers also break the method's requirement of Gaussian noise, on purpose.

## 3. Detecting a plume

A yes-or-no answer cannot be scored on one scene.
Each variant is 200 scenes of 100 × 100 cells that differ only in their noise, and it passes when its share of "yes" is on the right side of a limit: at most 3 % when there is no source (the asked 1 %, with room for 200 scenes), at least 90 % when there is one.

<!-- table: empty_and_leaking_scenes_v1 detection -->
| Variant | Scenes saying yes | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| no source | 0 of 200 | pass | pass | the sentence |
| 500 kg/h | 200 of 200 | pass | pass | the sentence |
| 60 kg/h | 200 of 200 | pass | pass | principle `detection_limit` |
| 25 kg/h | 3 of 200 | fail | fail | principle `detection_limit` |
| no source, four times the cells | 0 of 100 | pass | pass | principle `multiple_comparisons` |
<!-- end table -->

The variant at 25 kg/h is a real source reported as absent, and it is expected to fail.

The bench also measured what selection could not rank, over 100 scenes per rate:

<!-- table: empty_and_leaking_scenes_v1 curve -->
| Source rate (kg h⁻¹) | 25 | 30 | 40 | 50 | 60 |
| --- | --- | --- | --- | --- | --- |
| `peak_exceedance_test`, scenes detected | 1 % | 9 % | 46 % | 89 % | 100 % |
| `connected_excess_test`, scenes detected | 11 % | 30 % | 79 % | 98 % | 100 % |
<!-- end table -->

The group test sees a source about a fifth fainter than the test selection chose.
It gave two false alarms in 200 empty scenes, and the peak test none.
These curves are for a 3 m s⁻¹ wind, 30 m cells and 40 ppm m of retrieval noise.

## 4. Mapping a methane column

The referee is a random field with a Matérn covariance, 12 ppb in standard deviation over 60 km, sampled by 250 scattered soundings from each of three overpasses with 6 ppb of noise.
The runner and the scores are those of the sea level scenario.

<!-- table: basin_xch4_field_v1 map -->
| Variant | Skill | Calibration | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.97 | 1.07 | pass | pass | the sentence |
| length scale assumed twice too long | 0.96 | 3.05 | fail | fail | precondition `prior_covariance_declared` |
| one overpass withheld, scored at its soundings | 0.76 | 1.04 | pass | pass | principle `sampling_adequacy` |
| 10 % outliers, flagged | 0.97 | 1.06 | pass | pass | clause `select_valid_soundings` |
| 10 % outliers, not flagged | 0.89 | 4.01 | fail | fail | precondition `noise` |
<!-- end table -->

The pattern is the one the sea level scenario showed: a wrong covariance barely changes the map and ruins its error bars.

## 5. Fitting a detection curve

A year of 300 overpasses of sources from 10 to 200 kg h⁻¹, in winds from 2 to 8 m s⁻¹, each decided by the group test the detection sentence chose.
The referee's curve is the share of 200 scenes it detects at each of ten rates over wind, in a 4 m s⁻¹ wind: in this plume the column scales with the rate over the wind, so one wind gives the curve every wind shares.
A variant passes when the fitted curve is nowhere more than 0.2 from the referee's.

<!-- table: detection_curve_from_overpasses_v1 fit -->
| Variant | Largest gap to the curve | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| a year of sources from 10 to 200 kg/h | 0.08 | pass | pass | the sentence |
| only sources from 150 to 600 kg/h | 1.00 | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

Over ten more years of overpasses, the gap of each curve the clause could fit:

<!-- table: detection_curve_from_overpasses_v1 fits -->
| Strategy | Smallest gap | Mean gap | Largest gap |
| --- | --- | --- | --- |
| `logistic_regression` | 0.07 | 0.12 | 0.17 |
| `binned_detection_fraction` | 0.29 | 0.39 | 0.50 |
<!-- end table -->

What the numbers say:

- **A year that never samples the rise of the curve has no curve.** Every overpass of a source from 150 kg h⁻¹ was detected, so the logistic fit has no finite maximum, and the gap is scored as 1, the largest a gap between two probabilities can be.
- **The binned curve is three times further off than the logistic one.** Ten equal bins over rates over wind from about 1 to 100 put the whole rise of the curve in one or two bins. The clause rules it out for this sentence anyway: it needs a well-sampled year, and the sentence declares that a year is not.

## 6. Comparing two detectors

The group test against the peak test, on the same scenes: 1200 scenes simulated once, half of them with a source from 20 to 80 kg h⁻¹, and 200 studies that each draw the sentence's 400 labelled scenes from them.
Two equally good detectors are the group test against itself run on a second retrieval of each scene, with independent noise.

<!-- table: paired_detector_comparison_v1 comparison -->
| Variant | Studies saying better | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| groups against the peak | 98 % | pass | pass | the sentence |
| groups against themselves, rerun | 2 % | pass | pass | principle `paired_comparison` |
| groups against the peak, 40 scenes | 4 % | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

Each test the clause could run, on the same studies:

<!-- table: paired_detector_comparison_v1 tests -->
| Strategy | Says better when it is | Says better when equal |
| --- | --- | --- |
| `mcnemar_test` | 98 % | 2 % |
| `two_proportion_z_test` | 69 % | 0 % |
<!-- end table -->

What the numbers say:

- **The paired test finds the better detector, and does not invent one.** It says the group test is better in 98 % of studies, and says so of two equally good tests in 2 %, within the 5 % the sentence allows.
- **Ignoring the pairs costs a third of the studies.** The unpaired test treats the two columns of answers as independent samples, so the scenes both tests get right or both get wrong count as noise, and it finds the difference in 69 % of studies. The clause rules it out for this sentence, which declares its scenes paired.
- **Forty labelled scenes are too few.** The difference rests on the scenes where the two tests disagree, and forty scenes hold too few of them.

## 7. Estimating a year's emissions

A facility emitting during 60 % of its 50 overpasses a year, at a lognormal rate with a median of 60 kg h⁻¹ while on, seen only when the group test detects its plume; its true mean rate is 46 kg h⁻¹.
The sentence is given the detection curve fitted to the referee's scenes, and the thinned point process gives a 90 % interval for each of 30 simulated years.

<!-- table: annual_emissions_from_overpasses_v1 interval -->
| Variant | Years held | Median error | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| the curve the referee gives | 100 % | +2.9 % | pass | pass | the sentence |
| a curve ten times too optimistic | 77 % | −25.2 % | fail | fail | principle `detection_bias` |
<!-- end table -->

What the numbers say:

- **With the right curve the interval is calibrated.** The 90 % interval held the true mean in all 30 years, and the median is within 3 % of it on average.
- **An optimistic curve turns missed plumes into a facility switched off.** The median falls by a quarter, and the interval held the truth in 23 of 30 years.

## 8. Deriving currents from a sea level map

The referee is a Matérn-5/2 field of 10 cm over 100 km, drawn by random Fourier features so that its slopes and curvatures are exact [@rahimi2007random], on a grid of 64 by 64 cells of 25 km; the map the solver gets adds 2 cm of white noise.
The ocean balances it by geostrophy away from the equator and by the β-plane balance near it, blended as `blended_beta_plane_geostrophy` states, and each variant is scored over four maps.

<!-- table: geostrophic_currents_from_a_map_v1 currents -->
| Variant | Skill | Calibration | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| 30° N to 44° N | 0.76 | 1.06 | pass | pass | the sentence |
| 8° S to 6° N | -31.21 | 3.41 | fail | fail | precondition `away_from_equator` |
| length scale of 40 km on a 25 km grid | 0.68 | 3.15 | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

The skill of each strategy the clause could run:

<!-- table: geostrophic_currents_from_a_map_v1 skills -->
| Strategy | 30° N to 44° N | 8° S to 6° N |
| --- | --- | --- |
| `f_plane_geostrophy` | 0.76 | -31.21 |
| `blended_beta_plane_geostrophy` | 0.76 | 0.52 |
<!-- end table -->

What the numbers say:

- **Away from the equator the error bars are right.** The errors in units of them have a root mean square of 1.06.
- **Across the equator the f-plane currents are worse than none.** f vanishes there and the ocean is not in f-plane balance, so their squared error is about thirty times the currents' own; the blended balance keeps a skill of 0.52 there, and is the same method as the f-plane away from it.
- **A field the grid barely resolves keeps its skill and loses its error bars.** A centred difference over two cells of 25 km misses part of a slope that turns over 40 km, an error the bars do not count, so the errors are three times the bars.

## 9. Filling cloud gaps

A month of daily maps of 60 by 120 cells of 5 km, six modes of Matérn patterns whose amplitudes follow an AR(1) from day to day, and clouds over 40 % of each day where a smooth random field is highest.
The fill is the EOF reconstruction with the binding's ten modes; a variant passes when the estimated error is within a factor of 1.5 of the error the fill made under the clouds.

<!-- table: sst_cloud_gaps_v1 gaps -->
| Variant | Error under clouds (K) | Estimated (K) | Ratio | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- | --- |
| clouds blind to the sea | 0.33 | 0.49 | 1.48 | pass | pass | the sentence |
| clouds over cold water | 0.76 | 0.41 | 0.54 | fail | fail | principle `missing_not_at_random` |
<!-- end table -->

Each estimate the clause could give, over the true error:

<!-- table: sst_cloud_gaps_v1 ratios -->
| Strategy | clouds blind to the sea | clouds over cold water |
| --- | --- | --- |
| `cloud_shaped_holdout` | 1.48 | 0.54 |
| `random_holdout` | 0.79 | 0.35 |
<!-- end table -->

What the numbers say:

- **The cloud-shaped hold-out errs on the safe side here.** It says half as much again as the error the fill made under the clouds, within the factor of 1.5 we allow.
- **A random hold-out says too little.** A single held cell sits among clear neighbours, which a cloud seldom leaves; the clause rules it out for this sentence anyway, since it needs clouds blind to the sea.
- **Clouds over cold water double the error, and neither hold-out sees it.** Both hold out cells that were clear, and those are warmer than the cells under the clouds, so what the fill gets wrong there is out of their reach.

## 10. Forecasting sea level ten days ahead

Five pairs of modes that turn once a period and decay, each with a Matérn pattern on 40 by 40 cells, driven by white noise.
The linear inverse model is fitted on the training record, hindcasts the next year at ten days, and is scored against persistence; the same model over twenty years of the same world says what its skill is beyond one year.
A variant passes when the year's verdict is the long record's and the two skills are within 0.1.

<!-- table: sla_forecast_v1 forecast -->
| Variant | Skill, one year | Skill, long record | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| modes of 30 to 120 days, two years to fit on | +0.55 | +0.62 | pass | pass | the sentence |
| modes of 400 to 1200 days | -0.67 | -1.07 | fail | fail | principle `reference_forecast` |
| six weeks to fit on | -0.11 | -0.06 | pass | pass | principle `sampling_adequacy` |
<!-- end table -->

What the numbers say:

- **With two years of propagating modes, one year gives the right verdict.** The model beats persistence over the year and over twenty years, by about as much.
- **Slow modes are hard to beat, and harder to fit.** The verdict (it does not beat persistence) is the long record's, but two years hold too few of the modes' turns to fit how slowly they decay, and one year puts the skill 0.4 from the long record's.
- **Six weeks are too few to fit thirty patterns on.** The model learns the noise of its record and does not beat persistence, and the year says so.

## 11. Attributing a heatwave to warming

Sixty records of a region's hottest day a year, each drawn from a GEV whose location moves with the global mean temperature, which rises over the record with year-to-year noise.
The plan fits that GEV by HMC and reads the probability ratio of the last year's maximum, in last year's climate against one 1.2 °C cooler, off the posterior draws.
A variant passes when the 90 % interval holds the true ratio in at least 81 % of the records (two binomial standard deviations below the 54 of 60 expected).

<!-- table: heatwave_attribution_v1 attribution -->
| Variant | Records held | Median log error | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| a location linear in the warming | 85 % | -0.02 | pass | pass | the sentence |
| a warm record, a location rising faster as it warms | 60 % | +1.39 | fail | fail | principle `counterfactual` |
<!-- end table -->

What the numbers say:

- **When the location is linear in the warming, the interval holds the ratio.** It held it in 51 of 60 records, within two standard deviations of the 54 a 90 % interval should hold, and in the median record the estimated ratio is 2 % below the truth (a log error of −0.02).
- **A cooler climate that was never observed is read off the fitted line.** When the record starts warm and the location rises faster as it warms, the fit draws a straight line through the warm years and extends it to the cooler climate; the median ratio comes out about four times the truth (a log error of +1.39) and the interval holds it in 60 % of the records.

## 12. Filling a gap in the Florida Current record

The first scenario on a real record: the daily transport of the Florida Current from the seabed cable at 27°N, 1982 to 2022, from NOAA's archive (made freely available by NOAA's Western Boundary Time Series project).
A tenth of the measured days is withheld in blocks of ten, and the plan (a Kalman smoother with an exponential covariance, fitted to the days left) fills them.
The truth is the cable's own reading on those days, so its error is in the score; the rung is `real_truth`, but the withheld days come from the same instrument.
A variant passes when it beats a straight line across the gap, its 90 % interval holds between 85 % and 95 % of the withheld days, and it equals a dense Gaussian process with the same kernel; these limits were written before the data were opened.

<!-- table: florida_current_gaps_v1 series -->
| Variant | Error (Sv) | Straight line (Sv) | Skill over the line | Days held by the 90 % interval | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| covariance fitted to the visible days | 2.03 | 2.07 | +0.036 | 89 % | pass | pass | the sentence |
| time scale assumed ten times too long | 2.07 | 2.07 | +0.001 | 39 % | fail | fail | precondition `prior_covariance_declared` |
<!-- end table -->

What the numbers say:

- **The smoother is right, and here it is barely better than a straight line.** Its error is 2 % smaller. Across a short gap both draw nearly the same curve: the fitted covariance forgets with a time scale of 14 days, and most of the gaps last ten (a few, where two blocks meet, last twenty).
- **The fit finds no reading noise.** The cable's daily means are already filtered, and the noise variance ends at the lowest value the scenario allows.
- **What it adds is the interval.** The straight line says nothing of its error; the smoother's 90 % interval holds 89 % of the withheld days.
- **The interval is only as good as the time scale.** Assumed ten times too long, the time scale hardly moves the estimate, and the interval holds 39 % of the days.
- **The filter is not the smoother.** The smoother equals the Gaussian process given every reading; the filter equals one given only the past, and the scenario checks the two apart.

## 13. One station: Madrid Retiro

Five questions on one real record: the daily temperatures and rain at Madrid Retiro from 1920 to 2024 (GHCN-Daily, [Menne et al. 2012](https://doi.org/10.7289/V5D21VHZ)), with the global mean temperature of each year from the [Indicators of Global Climate Change 2025](https://doi.org/10.5281/zenodo.21494229).
Each question is scored on four periods called decades here (1986–1995, 1996–2005, 2006–2015 and the nine years 2016–2024), each forecast from the station's earlier years alone.
The rung is `real_truth`: the truth is what the station read, its own errors included.

The limits and the predictions were written before any score was seen. Three things were changed after a first run on the same decades: the network is scored over four random starts instead of one, the record stops at its last complete year, and the mean chances of the hot-spell question were added.
Five predictions were wrong. The tables keep them in the column "Predicted", and the scenario files say why the record showed otherwise.
"Skill" is 1 − score / baseline score, so 0 is no better than the baseline, and "Decades won" counts the decades in which it was better.

### An interval that promises 90 %

A straight line in the last seven days forecasts tomorrow's high, and split conformal prediction sizes the interval from the errors of the ten years before.
The score is the interval score (°C): the width, and a penalty for each day outside. The baseline is the interval of a bell curve with the same errors' mean and spread.
A variant passes when the interval holds between 87 % and 93 % of the days.

<!-- table: madrid_next_day_interval_v1 station -->
| Variant | Score | Baseline | Skill | Decades won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one width, judged over all days | 10.556 | 10.575 | +0.002 | 4 of 4 | pass | pass | the sentence |
| the same width, judged in each season | 10.556 | 10.575 | +0.002 | 4 of 4 | fail | fail | strategy `split_conformal_interval` |
| width sized on summer days, used all year | 10.567 | 10.884 | +0.029 | 4 of 4 | pass | fail | precondition `exchangeable` |
<!-- end table -->

<!-- table: madrid_next_day_interval_v1 seasons -->
| Variant | All days | Winter | Spring | Summer | Autumn |
| --- | --- | --- | --- | --- | --- |
| one width, judged over all days | 90 % | 92 % | 85 % | 91 % | 92 % |
| width sized on summer days, used all year | 89 % | 92 % | 84 % | 90 % | 91 % |
<!-- end table -->

- **The promise is kept on average, in every decade.** The share held stays between 89 % and 91 % from one decade to the next.
- **It is not kept in spring.** One width for the whole year is too narrow for spring and a little too wide for winter and autumn. This is what the knowledge base says the method hides: the guarantee is on average, not for each kind of day.
- **A bell curve does as well here.** The errors are close enough to one that the two intervals score alike.
- **Sizing on summer days alone did no harm**, against the prediction: summer's errors are about as large as the year's.

### Rain tomorrow, yes or no

The chance of rain (1 mm or more) tomorrow from how far apart today's highest and lowest temperatures are.
The score is the Brier score, the squared error of the chance; the baseline is how often it rains in that calendar month.

<!-- table: madrid_rain_tomorrow_v1 station -->
| Variant | Score | Baseline | Skill | Decades won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| an S-shaped curve | 0.129 | 0.134 | +0.036 | 4 of 4 | pass | pass | the sentence |
| the share of rainy days in each of ten bins | 0.128 | 0.134 | +0.045 | 4 of 4 | pass | pass | the sentence |
| the S-shaped curve, judged at its two ends as well | 0.129 | 0.134 | +0.036 | 4 of 4 | fail | fail | strategy `logistic_regression` |
| the S-shaped curve fitted to winter days, used all year | 0.129 | 0.134 | +0.035 | 4 of 4 | pass | fail | strategy `logistic_regression` |
<!-- end table -->

- **One number already beats the calendar**, by about 4 %, in all four decades.
- **Fitted to the whole year, the S-shaped curve is wrong at an end.** Among the twentieth of the days with the smallest or the largest ranges, its mean chance is off by up to 10 points, against 2 for the bins.
- **Ten plain bins do better than the S-shaped curve.** With thirty thousand days there is no need to assume a shape. Selection puts the bins first as well, because they are cheaper.
- **A curve fitted to winter days serves the whole year**, against the prediction, and is off by only 4 points at its ends. So the misfit at the ends is of this fit, not of every S shape.

### A small network against a straight line

Tomorrow's high from the last seven days, by a network of two layers of 64 and by a straight line. The score is the squared error (°C²), averaged over four networks from different starts.

<!-- table: madrid_next_day_network_v1 station -->
| Variant | Score | Baseline | Skill | Decades won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trained on every earlier week | 5.927 | 6.009 | +0.014 | 4 of 4 | pass | pass | the sentence |
| trained on weeks below 30 °C, asked about hotter ones | 6.367 | 6.132 | -0.038 | 0 of 4 | fail | fail | precondition `exchangeable` |
<!-- end table -->

- **The network wins by about 1 %, which is hardly a win.** Its error is 2.43 °C against 2.45 °C, one of the four networks was no better than the line, and on the hottest twentieth of the days the line is the better one (2.09 °C against 2.16 °C).
- **Asked about heat it never saw, it loses to the line over all those days**, whichever of the four starts it had, and gives no warning. On the hottest twentieth of them it is the better one (2.00 °C against 2.42 °C), so the loss is on the milder of the hot days, and in 1996–2005 it is close to a tie.

### The hottest day of the year

A generalised extreme value distribution of each later year's hottest day. The plan's location moves with the global mean temperature; the baseline, fitted by L-moments, has no place for it.
The plan is given the global mean temperature that the later years turned out to have, as a warming scenario would supply it, so its skill is that of the link to warming and not of a forecast of the warming.
The score is the CRPS (°C), which for a single number is the distance to it. A log score would be infinite for a year hotter than a fitted distribution allows.

<!-- table: madrid_hottest_day_v1 station -->
| Variant | Score | Baseline | Skill | Decades won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| every earlier year, moving with global warming | 0.844 | 1.329 | +0.365 | 3 of 4 | fail | pass | the sentence |
| the last fifteen years alone, moving with global warming | 1.110 | 1.329 | +0.165 | 2 of 4 | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

- **Knowing the warming removes a third of the error, and that is not yet a win.** Most of the gain is in the last two decades, and in 1996–2005 it made the forecast worse. The skill averages 0.25 over the decades and varies by 0.37 between them, so it is within [the margin](#results-margin). Four decades of one station cannot tell it from luck.
- **Fifteen recent years beat a century without warming in total, but not decade by decade**: on average over the decades they lose to it. They are also worse than the century with it: the fitted slope runs from −4 to +7 °C per degree of global warming, against +0.5 to +3 on all the years.

### How often a later year reaches a level

The chance that a year reaches three levels, from the peaks over a threshold. The plan counts a hot spell once; the baseline counts every hot day as its own event. The score is the Brier score.

<!-- table: madrid_hot_years_v1 station -->
| Variant | Score | Baseline | Skill | Decades won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a cooler day ends a hot spell | 0.167 | 0.128 | -0.302 | 1 of 4 | fail | pass | the sentence |
| five cooler days end a hot spell | 0.221 | 0.128 | -0.725 | 1 of 4 | fail | pass | strategy `runs_declustering` |
| half the days are above the threshold | 0.384 | 0.128 | -2.003 | 0 of 4 | fail | fail | strategy `gpd_poisson_return_period` |
<!-- end table -->

The mean chance each count gives, beside how often the levels were reached:

<!-- table: madrid_hot_years_v1 counts -->
| Count | Years fitted | Years held out |
| --- | --- | --- |
| a cooler day ends a hot spell | 58 % | 61 % |
| five cooler days end a hot spell | 50 % | 51 % |
| half the days are above the threshold | 30 % | 33 % |
| every hot day its own event | 77 % | 80 % |
| what happened | 48 % | 83 % |
<!-- end table -->

- **The plan lost to the wrong count, and the wrong count is still wrong.** In the years it was fitted to, counting every hot day gives a chance 29 points too high, counting a spell once 10 points, and ending a spell only after five cooler days 2 points.
- **Three of the four later decades were hotter than the trend.** The fit lets only the rate of peaks change with time, not their size, and gives those decades too low a chance (68 % for 2016–2024, when every level was reached every year). Counting every day raises the chance, and the two errors partly cancel. In 1996–2005, when the trend was right (61 % against 60 %), counting a spell once won. A better score here is not a better method.
- **A threshold that half the days pass is too low.** The chance comes out far too low in both periods.

## 14. Writing a covariance with few features

Sections 14 to 17 put four methods from the papers of Särkkä's group to the rivals a problem would otherwise use.
They are kept here, the losers too, so that nobody has to run the comparison again.

A covariance along a 1600 km altimeter track is written as a product of 32 features a point, so that a long record can be mapped without its full matrix.
Three rules choose the features: sine waves in a box (`hilbert_space_features`), evenly spaced frequencies (`midpoint_fourier_features`) and frequencies weighed by Bayesian quadrature (`bayesian_fourier_features`, Galvis-Florez et al., 2026).
Each rule is searched for its best setting against the exact covariance, so none loses for its tuning.
A variant passes when no element of the covariance is off by more than a thousandth of the variance.

<!-- table: track_covariance_features_v1 features -->
| Variant | Largest error | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| 16 length scales, 32 features | 3.0 × 10⁻⁶ | pass | pass | the sentence |
| the same, weighed by Bayesian quadrature | 2.6 × 10⁻³ | fail | fail | criterion `accuracy` |
| Bayesian quadrature with 64 features | 1.1 × 10⁻⁷ | pass | pass | criterion `accuracy` |
| 64 length scales, 32 features | 1.7 × 10⁻¹ | fail | fail | criterion `accuracy` |
| a Matérn-3/2 covariance, 64 features | 3.1 × 10⁻³ | fail | fail | criterion `accuracy` |
<!-- end table -->

The largest error of each rule, over the variance:

<!-- table: track_covariance_features_v1 feature_errors -->
| Strategy | 16 length scales, 32 features | 16 length scales, 64 features | 64 length scales, 32 features | a Matérn-3/2 covariance, 64 features |
| --- | --- | --- | --- | --- |
| `hilbert_space_features` | 3.0 × 10⁻⁶ | 3.4 × 10⁻¹⁵ | 1.7 × 10⁻¹ | 3.1 × 10⁻³ |
| `midpoint_fourier_features` | 4.2 × 10⁻⁶ | 1.0 × 10⁻¹⁵ | 1.4 × 10⁻¹ | 2.4 × 10⁻³ |
| `bayesian_fourier_features` | 2.6 × 10⁻³ | 1.1 × 10⁻⁷ | 3.2 × 10⁻¹ | 7.7 × 10⁻³ |
<!-- end table -->

What the numbers say:

- **Bayesian quadrature is the least accurate of the three on every variant.** For a smooth covariance it is hundreds of times off the other two at 32 features; for a rough one (Matérn-3/2) two to three times.
- **It works, with more features.** At 64 features it is far inside the tolerance. The other two are at round-off there.
- **Its own error estimate is too small when it matters.** With 14 frequencies on a track of 16 length scales it states an error of 0.002 and makes one of 0.99: the variance it reports is the same at every separation, and does not see how fast the integrand turns.
- **What decides is how many length scales the record has per feature.** Over 64 length scales no rule is of use with 32 features.
- **Not tested:** frequencies that cannot be placed freely (fixed by an instrument, or by an earlier fit), where neither rival applies as it is.

## 15. Running a chaotic model

Lorenz's three-variable convection model is stepped for eight time units, the truth run of an assimilation test.
Its rival solves for every step of the run at once by Newton's method, so that the work can be spread over time (`parallel_newton_integration`, Iacob et al., 2025).
The truth is an eighth-order scheme run to round-off.
A variant passes when the state at the end is within a thousandth of it, and the method converged.

<!-- table: chaotic_trajectory_v1 runs -->
| Variant | Error at the end | Corrections of the whole run | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| eight time units, stepped | 3.2 × 10⁻⁵ | stepped | pass | pass | the sentence |
| the same, in steps twice as long | 1.4 × 10⁻³ | stepped | fail | fail | criterion `accuracy` |
| all steps at once, from the start state | 2.4 × 10² | 2 | fail | fail | precondition `nearby_trajectories_converge` |
| all steps at once, from a coarse run | 2.2 × 10⁷ | 4 | fail | fail | precondition `nearby_trajectories_converge` |
| one time unit at once, from the start state | 1.6 × 10⁻⁷ | 10 | pass | pass | precondition `nearby_trajectories_converge` |
| two time units at once, from the start state | 2.8 × 10⁴ | 7 | fail | fail | precondition `nearby_trajectories_converge` |
| four time units at once, from a coarse run | 5.8 × 10⁻⁷ | 4 | pass | pass | precondition `nearby_trajectories_converge` |
| a settling oscillator, ten time units at once, from a coarse run | 5.5 × 10⁻¹⁰ | 2 | pass | pass | precondition `nearby_trajectories_converge` |
| the same, from the start state | 4.5 × 10¹ | 2 | fail | fail | strategy `parallel_newton_integration` |
<!-- end table -->

What the numbers say:

- **Where it converges, it lands on the stepped run**, in two to ten corrections of the whole run here. It is no more accurate, and each correction costs several times a run, so it pays only with many processors.
- **In a chaotic model the window decides.** One time unit converges and two do not; a guess from a run at ten times the step carries it to four, and not to eight.
- **A model that settles still needs a fair guess.** The van der Pol oscillator converges from a coarse run and blows up from a guess that stays at the start state, where errors still grow.
- **A chaotic run needs a shorter step than its scheme's order suggests.** Steps of 0.01 miss the thousandth at eight time units, because the early errors have grown about a thousandfold by then.

## 16. Drawing a hidden bloom from cell counts

The log concentration behind 500 daily cell counts is drawn by the no-U-turn sampler on the independent kicks that drive it (`hamiltonian_path_sampler`), and by an auxiliary Kalman sampler (`auxiliary_kalman_sampler`, Corenflos and Särkkä, 2023), which smooths a noisy copy of the last path and accepts or refuses the result.
A variant passes when the 90 % interval holds between 85 % and 95 % of the days, over four records.

<!-- table: cell_count_path_v1 paths -->
| Variant | Days held | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- |
| sampled through its kicks | 90 % | pass | pass | the sentence |
| the auxiliary Kalman sampler | 90 % | pass | pass | strategy `auxiliary_kalman_sampler` |
| a memory taken ten times too long | 22 % | fail | fail | precondition `prior_covariance_declared` |
<!-- end table -->

Both draw from the same posterior, so what separates them is the work: independent draws for a thousand passes through the series, forward or back, without the warm-up.

<!-- table: cell_count_path_v1 draws -->
| Strategy | Days | Draws per 1000 passes, median day | Worst day | Steps for one draw, median day |
| --- | --- | --- | --- | --- |
| `hamiltonian_path_sampler` | 500 | 10.2 | 5.81 | 49 |
| `hamiltonian_path_sampler` | 2000 | 4.8 | 2.48 | 104 |
| `auxiliary_kalman_sampler` | 500 | 7.3 | 0.82 | 45 |
| `auxiliary_kalman_sampler` | 2000 | 2.2 | 0.17 | 149 |
<!-- end table -->

What the numbers say:

- **The auxiliary sampler is right, and gives fewer independent draws for its work.** The gap is modest at the median day and large at the worst one, and grows with the length of the series.
- **A pass is not a unit of time.** One of its passes is a Kalman filter, with matrix products at every step, against one product with a vector for a pass of the rival, so on one processor the gap in time is wider than in the table.
- **The longer series costs both of them more steps a draw.**
- **Not tested:** a graphics card, where both kinds of pass can be split over time, which is the case the auxiliary sampler was made for.

## 17. Smoothing a fast thermistor

Forty seconds of a noisy thermistor, read 100 times a second, are smoothed from reading to reading by the Kalman smoother, and as one unbroken signal by stepping the rates of change of the estimate and its variance forward and back (`continuous_time_smoother`, after Razavi et al., 2025).
Both are held against the exact posterior from the dense covariance matrix.
A variant passes when the estimate is within a fifth of a standard deviation of the exact one and its variance within 5 %.

<!-- table: fast_thermistor_v1 smoothers -->
| Variant | Gap of the estimate (standard deviations) | Gap of its variance (share) | Outcome | Expected | Tests |
| --- | --- | --- | --- | --- | --- |
| 100 readings a second, noise twice the spread | 0.000 | 0.000 | pass | pass | the sentence |
| the same, as one signal | 0.064 | 0.018 | pass | pass | precondition `near_continuous_record` |
| noise a tenth of the spread, as one signal | ran away | ran away | fail | fail | precondition `near_continuous_record` |
| one reading a second, as one signal | 0.250 | 0.146 | fail | fail | precondition `near_continuous_record` |
| noise a tenth of the spread | 0.000 | 0.000 | pass | pass | strategy `kalman_smoother` |
<!-- end table -->

What the numbers say:

- **The Kalman smoother is exact at any spacing**, and costs no more.
- **As one signal the answer is close only when no single reading matters much**: readings a five-hundredth of the time scale apart, with noise twice the spread. With precise readings the stepping runs away, and with one reading a second its variance is off by 15 %.
- **Not tested:** a model that is only written as a rate of change, nonlinear or driven by a signal, where the Kalman smoother does not apply as it is. That is where the continuous form may be worth its trouble.

## 18. A network of stations: Spain

Three questions on one real record: the mean daytime high and the mean yearly rain of 2010 to 2019 at 149 stations of Spain (GHCN-Daily, [Menne et al. 2012](https://doi.org/10.7289/V5D21VHZ)); 145 of them have enough days of rain.
In some dates of the record day and month are swapped: January to June 2019 at 69 stations, and copies of later days in January to June 2016 at one. The reader puts them right (`rows_with_true_dates`); before it did, no score below differed by more than 0.5 % and no outcome differed.
The rung is `real_truth`: the truth is what the held-out stations read.

Half the stations stand in Catalonia.
So the country is cut into squares of 200 km, each square is estimated from the stations outside it, and a square counts once in a score however many stations it has.
"Skill" is 1 − score / baseline score, and "Parts won" counts the squares, regions or random draws in which it was above 0.
Where a grid of squares starts is arbitrary, and the scores move with it, so each test is done four times with the grid moved by half a square. The parts of different grids overlap, and are not independent.
The limits and the predictions were written before any score was seen. The four grids, the map's baseline of twelve nearest stations, and the averaging of the rain test's random split over five draws were added after a first run.

### A map of the mean daytime high

A straight line in height is fitted to the stations that are left, and what it does not explain is interpolated: by optimal interpolation (kriging), its covariance read from the stations' semivariance, and in the baseline by weights of one over the squared distance.
The score is the squared error (°C²).

<!-- table: spain_mean_high_map_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| covariance read from the semivariance | 1.292 | 2.827 | +0.543 | 65 of 95 | pass | pass | the sentence |
| the same, at the tenth of the stations farthest from the line in height | 1.703 | 7.863 | +0.783 | 33 of 35 | pass | pass | strategy `inverse_distance_weighting` |
| a length scale ten times too short | 3.019 | 2.827 | -0.068 | 47 of 95 | fail | fail | precondition `prior_covariance_declared` |
| the effect of height left in the temperatures | 13.292 | 2.827 | -3.702 | 22 of 95 | fail | fail | strategy `empirical_variogram` |
| the baseline kept to its twelve nearest stations | 1.292 | 1.950 | +0.337 | 68 of 95 | pass | pass | strategy `inverse_distance_weighting` |
| the semivariance against a covariance fitted by maximum likelihood | 1.292 | 1.308 | +0.012 | 38 of 95 | pass | pass | the sentence |
<!-- end table -->

- **Kriging is worth it here.** Its error is 1.1 °C against 1.7 °C for distance weights, and against 1.4 °C when those keep to their twelve nearest stations.
- **It gains most where the baseline cannot follow**: at the fifteen stations farthest from the line in height, 1.3 °C against 2.8 °C.
- **The covariance matters.** With a length scale ten times too short the advantage is gone. With the effect of height left in, the semivariance describes the mountains, and the error is 3.6 °C.
- **Reading the covariance off the semivariance is as good as maximum likelihood** for this map.

### Which way of holding stations out tells the truth

A region of 400 km is hidden, the map's error there is claimed from the stations left, and the region then gives the error made. A region needs five stations to be asked about, and the squares held out inside a claim do not.
The score is the distance between the claim and the error made (°C), and the baseline claims it from random tenths of the stations.
A variant passes when it beats the random tenths, and its claim over all the regions, as a root mean square, is within a fifth of the error made.

<!-- table: spain_error_on_unseen_regions_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| squares of 200 km | 0.476 | 0.501 | +0.051 | 13 of 27 | fail | pass | the sentence |
| squares of 400 km, as large as the region asked about | 0.497 | 0.501 | +0.008 | 15 of 27 | pass | pass | strategy `blocked_cross_validation` |
| squares of 25 km, smaller than the reach of the correlation | 0.479 | 0.501 | +0.045 | 22 of 27 | fail | fail | strategy `blocked_cross_validation` |
<!-- end table -->

<!-- table: spain_error_on_unseen_regions_v1 claims -->
| Held out | Error claimed (°C) | Error made (°C) | Difference |
| --- | --- | --- | --- |
| random stations | 1.02 | 1.56 | −34.5 % |
| squares of 200 km | 1.16 | 1.56 | −25.6 % |
| squares of 400 km, as large as the region asked about | 1.54 | 1.56 | −0.9 % |
| squares of 25 km, smaller than the reach of the correlation | 1.06 | 1.56 | −31.8 % |
<!-- end table -->

- **A random split claims an error a third too small.** A station held out at random keeps its neighbours, which the middle of an empty region does not have.
- **The larger the squares, the larger the claim.** At 25 km they are hardly better than random stations, and at 200 km the claim is still a quarter too small, against the prediction. Squares as large as the region asked about are right over all the regions.
- **Right on average is not right each time.** For a single region every split misses by about 0.5 °C, the largest squares as much as random stations, because regions differ. The split says what error to expect of such regions, not which one this region will have.

### Yearly rain where there is no gauge

The logarithm of the yearly rain from position, height and the mean daytime high, by a Gaussian process with a squared-exponential kernel, and by a straight line in the same four numbers.
The score is the CRPS (mm), against a mean of about 700 mm a year.

<!-- table: spain_yearly_rain_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a Gaussian process, against a straight line in the same inputs | 114.041 | 140.028 | +0.186 | 55 of 92 | pass | pass | the sentence |
| the same, judged on its 90 % interval as well | 114.041 | 140.028 | +0.186 | 55 of 92 | pass | fail | principle `sampling_adequacy` |
| judged on its interval, random stations held out | 79.615 | 110.360 | +0.279 | 5 of 5 | pass | pass | principle `sampling_adequacy` |
| against the same process without the temperature | 114.041 | 120.160 | +0.051 | 54 of 92 | pass | pass | the sentence |
| a length scale a fifth of the fitted one | 211.209 | 140.028 | -0.508 | 21 of 92 | fail | fail | strategy `gaussian_process_regression` |
<!-- end table -->

<!-- table: spain_yearly_rain_v1 coverage -->
| Variant | Interval held | The baseline's held | Standard deviation of the logarithm |
| --- | --- | --- | --- |
| a Gaussian process, against a straight line in the same inputs | 87 % | 77 % | 0.25 |
| the same, judged on its 90 % interval as well | 87 % | 77 % | 0.25 |
| judged on its interval, random stations held out | 86 % | 89 % | 0.17 |
| against the same process without the temperature | 87 % | 85 % | 0.25 |
| a length scale a fifth of the fitted one | 89 % | 77 % | 0.46 |
<!-- end table -->

- **The process beats the line by 19 %** in squares it had no station in, and by 28 % when random stations are held out, which is the kinder question. Both have the temperature read at the held-out station, which a place without a thermometer would not.
- **Its 90 % interval holds 87 % away from the stations and 86 % beside them**, against the prediction that it would fail away from them: it is 40 % wider there, in the logarithm of the rain. The line's holds 77 % there.
- **The temperature helps a little**, 5 %, once position and height are known.
- **A length scale five times too short costs more than a wrong shape**: the process forgets its neighbours and does worse than the line.

## 19. A box of sea surface temperature: the Gulf Stream

Two questions on one small record: the daily temperature maps of 33 to 43° N and 55 to 65° W, 40 by 40 cells, 2012 to 2019 (NOAA's daily optimum interpolation, OISST v2.1, [Huang et al. 2021](https://doi.org/10.1175/JCLI-D-20-0166.1)).
The rung is `real_truth`, with a reservation: the product is itself interpolated from satellites, ships and buoys, so it is smoother than the sea.
"Skill" is 1 − score / rival's score, on squared errors (°C²).
The limits and the predictions were written before any score was seen; the variants added after the first run say so in the scenario files.

### What is under a cloud

The maps of 2018 and 2019 are hidden wherever MODIS on Aqua had no daytime value on the same day, which is 73 % of the cells: real clouds, and the gaps between passes.
Each of eight seasons is filled on its own, by the leading patterns of the season (`eof_reconstruction`, the method known as DINEOF), their number chosen by hiding clear values under the clouds of other days.
The rival draws a straight line in time at each cell, between the clear days on either side.
The front is the tenth of a season's cells and days with the steepest temperature.

<!-- table: gulf_stream_cloud_gaps_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a few patterns, against a line in time | 2.513 | 1.137 | -1.210 | 0 of 8 | fail | pass | the sentence |
| the same, scored on the steepest tenth | 5.921 | 3.190 | -0.856 | 0 of 8 | fail | fail | strategy `eof_reconstruction` |
| the same, judged on how steep the front stays | 2.513 | 1.137 | -1.210 | 0 of 8 | fail | fail | strategy `eof_reconstruction` |
| cells hidden for one or two days | 0.615 | 0.077 | -6.938 | 0 of 8 | fail | fail | strategy `linear_interpolation` |
| cells hidden for ten days or more | 4.474 | 2.375 | -0.883 | 0 of 8 | fail | pass | strategy `linear_interpolation` |
| one pattern only | 2.095 | 1.137 | -0.843 | 0 of 8 | fail | fail | strategy `eof_reconstruction` |
| the season of the years before taken out of both | 1.412 | 0.962 | -0.468 | 0 of 8 | fail | fail | strategy `eof_reconstruction` |
| the same, on days with a fifth of the box clear | 0.962 | 0.568 | -0.694 | 0 of 8 | fail | fail | principle `sampling_adequacy` |
| checked against the satellite's own readings | 2.505 | 1.517 | -0.652 | 0 of 8 | fail | fail | the sentence |
<!-- end table -->

<!-- table: gulf_stream_cloud_gaps_v1 degrees -->
| Variant | Error (°C) | The rival's (°C) | Slope kept along the front | The rival's |
| --- | --- | --- | --- | --- |
| a few patterns, against a line in time | 1.59 | 1.07 | 79 % | 96 % |
| the same, scored on the steepest tenth | 2.43 | 1.79 | 79 % | 96 % |
| the same, judged on how steep the front stays | 1.59 | 1.07 | 79 % | 96 % |
| cells hidden for one or two days | 0.78 | 0.28 |  |  |
| cells hidden for ten days or more | 2.12 | 1.54 |  |  |
| one pattern only | 1.45 | 1.07 | 70 % | 96 % |
| the season of the years before taken out of both | 1.19 | 0.98 | 75 % | 94 % |
| the same, on days with a fifth of the box clear | 0.98 | 0.75 |  |  |
| checked against the satellite's own readings | 1.58 | 1.23 |  |  |
<!-- end table -->

- **The patterns lose to a straight line in time**, in all eight seasons, against the prediction. The temperature of a cell changes slowly, and the patterns are blind to the order of the days: for a given number of patterns, shuffling the days gives the same fill.
- **It is not only the empty days.** On days with a fifth of the box clear, and with the season of the six years before taken out of both, the patterns still lose.
- **It is not only the smooth product.** An interpolated product might favour a line in time, so the last variant hides some of the satellite's own readings and checks against those. The patterns lose there too.
- **The claim holds: small features are smoothed away.** Along the hidden front the patterns keep less of the slope than the line does.
- **More patterns were chosen than was good.** Over all seasons together, one pattern did better than the number the hidden clear values asked for, though not in every season. A likely reason is that those values lie on days with something to see, and many of the hidden ones do not.
- **Not tested:** a version that knows the order of the days, by smoothing the patterns' amplitudes in time or by interpolating in space and time at once. That is the one to try before a larger map.

### The map ten days ahead

Each year from 2016 to 2019 is forecast from the four before it, starting from every day whose target lies in the same year.
The season (a mean and two harmonics of the year in each cell) is taken out first, and the forecast is of the departure from it.
A linear inverse model finds the 30 leading patterns of the departures and fits the linear map that carries them from one day to the next.
The first rival keeps today's departure. The second lets it fade, at a rate fitted to each cell on its own, and knows nothing of its neighbours.

<!-- table: gulf_stream_temperature_forecast_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| thirty patterns, against keeping today's departure | 1.639 | 1.847 | +0.113 | 4 of 4 | pass | pass | the sentence |
| against a departure that fades at each cell's own rate | 1.639 | 1.492 | -0.098 | 0 of 4 | fail | pass | principle `reference_forecast` |
| the same rival, scored on the steepest tenth | 4.160 | 3.818 | -0.089 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| one day ahead, against keeping today's departure | 0.632 | 0.186 | -2.399 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| ninety days to learn from | 2.982 | 1.847 | -0.614 | 0 of 4 | fail | fail | principle `sampling_adequacy` |
| ten patterns, against the fading departure | 1.695 | 1.492 | -0.136 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| sixty patterns, against the fading departure | 1.785 | 1.492 | -0.196 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
<!-- end table -->

<!-- table: gulf_stream_temperature_forecast_v1 degrees -->
| Variant | Error (°C) | The rival's (°C) |
| --- | --- | --- |
| thirty patterns, against keeping today's departure | 1.28 | 1.36 |
| against a departure that fades at each cell's own rate | 1.28 | 1.22 |
| the same rival, scored on the steepest tenth | 2.04 | 1.95 |
| one day ahead, against keeping today's departure | 0.80 | 0.43 |
| ninety days to learn from | 1.73 | 1.36 |
| ten patterns, against the fading departure | 1.30 | 1.22 |
| sixty patterns, against the fading departure | 1.34 | 1.22 |
<!-- end table -->

- **It beats keeping the departure by 11 %**, in all four years.
- **It loses to a departure that fades**, in all four years, against the prediction. So the gain came from the fading, which a cell can do alone, and not from the patterns.
- **The number of patterns is not the reason**: ten and sixty lose as well.
- **What the patterns leave out is lost at once.** One day ahead the error is almost twice that of keeping the map, most likely since thirty patterns cannot redraw today's map.
- **Judge a forecast against a rival that fades.** Beating a frozen map says little: here a method with no knowledge of space does it too.

#### What the forecasts look like

One number says who was closer, and not why.
So the maps of six variants are kept and scored again, without running the methods: how far the front lies from its place (the whole-cell shift that best lines up the two maps' slopes), how sharp the map is (the slope at its 90th percentile over the true map's), and the error by wavelength, in bands whose squares add up to the squared error.
Each cell gives the method's number against its rival's, and the predictions are in `configs/scores/gulf_stream_temperature_forecast_v1.yaml`.
None of these numbers changes an outcome above.

<!-- table: gulf_stream_temperature_forecast_v1 diagnostics -->
| Variant | Front from its place (km) | Sharpness (1 is right) | Error above 400 km (°C) | Error 150 to 400 km (°C) | Error below 150 km (°C) |
| --- | --- | --- | --- | --- | --- |
| thirty patterns, against keeping today's departure | 22 against 0 | 0.70 against 1.00 | 0.86 against 0.87 | 0.88 against 0.97 | 0.35 against 0.40 |
| against a departure that fades at each cell's own rate | 22 against 0 | 0.70 against 0.70 | 0.86 against 0.83 | 0.88 against 0.83 | 0.35 against 0.34 |
| one day ahead, against keeping today's departure | 0 against 0 | 0.81 against 1.00 | 0.38 against 0.27 | 0.62 against 0.30 | 0.33 against 0.13 |
| ninety days to learn from | 88 against 0 | 0.87 against 1.00 | 1.19 against 0.87 | 1.16 against 0.97 | 0.46 against 0.40 |
| ten patterns, against the fading departure | 22 against 0 | 0.67 against 0.70 | 0.85 against 0.83 | 0.92 against 0.83 | 0.36 against 0.34 |
| sixty patterns, against the fading departure | 22 against 0 | 0.72 against 0.70 | 0.91 against 0.83 | 0.91 against 0.83 | 0.36 against 0.34 |
<!-- end table -->

- **The variant that passes gives the flatter map.** Thirty patterns beat the frozen departure by 11 % on squared error, in all four years, and keep 70 % of the true slope. The frozen departure keeps all of it, since it is a real map ten days old. This was predicted.
- **Fading flattens a map just as much.** The departure that fades keeps 70 % too, against a predicted 75 %. A forecast with a small squared error gives up what it cannot place, so a flat map is the price of a low score and not a fault of the patterns.
- **The patterns lose at every scale.** Against the fading departure we predicted a tie above 400 km and a loss below. They lose above it as well, by 0.03 °C.
- **Most of the error is not in one band.** The band from 150 to 400 km was predicted to hold the most. It does for thirty patterns, by little: the wavelengths above 400 km hold almost as much, and more when the patterns have ninety days to learn from or number sixty.
- **The front hardly moves in ten days**, by a cell at most for all but one variant. With ninety days to learn from it is 88 km off, against a prediction of 28 km or less for every method.

What these diagnostics cannot say: the reference is itself an interpolated product, so 1 is as sharp as that product and not as the sea; the shift is one for the whole map, in cells of 28 by 22 km; and the bands take the box as periodic, so its edges add some error to each.

(results-deciding-rule)=
#### Which rule should decide

Until this comparison a method passed when its squared error was below its rival's.
We put that rule and five others to three tests: two copies of one method that differ only in their noise (how often does one pass?), pairs of made-up fronts of which one answer is better by construction, and the six variants above.
The rules, their limits and how to choose were written down before any result (`configs/scores/deciding_rules_v1.yaml`).
The margin asks that the gain, averaged over the years, exceeds its standard deviation between years; the guard, that the map is at most 10 % flatter than the rival's.

<!-- table: deciding_rules_v1 rules -->
| Rule | Passes a copy by chance | Passes the better answer | Passes the worse one, in the worst case | Passes the blur over the moved front (added later) | Real variants passed |
| --- | --- | --- | --- | --- | --- |
| one score | 51 % | 100 % | 0 % | 100 % | 1 of 6 |
| one score with a guard | 51 % | 100 % | 0 % | 0 % | 0 of 6 |
| one score with a margin | 7 % | 100 % | 0 % | 100 % | 1 of 6 |
| one score with a guard and a margin | 7 % | 100 % | 0 % | 0 % | 0 of 6 |
| all scores | 27 % | 63 % | 0 % | 0 % | 0 of 6 |
| any score | 100 % | 100 % | 100 % | 100 % | 4 of 6 |
<!-- end table -->

- **One score alone lets a copy pass half the time.** Of two copies, one is always a little ahead.
- **The margin repairs that, and costs nothing here.** A copy passes 7 % of the time, and every better answer still does. By the choice fixed in advance, one score with a margin is the rule the evidence supports. At half a standard deviation a copy passes 19 % of the time and no rule qualifies.
- **It changes no outcome above.** The one variant that passes gains 11 % on average, with 5 % between years.
- **The guard is a question about the purpose, which these tests cannot settle.** No pair written down in advance had a squared error that preferred the worse answer, so we added one afterwards: a front moved by three cells against one blurred until its slope is 0.62 of the true one. The squared error prefers the blur every time, and the guard refuses it. Someone who looks for the front wants that; someone who wants the heat in the box does not, since the blurred map is the closer one.
- **On the real record the guard would turn the one pass into a fail**, although the map is as flat as that of the fading departure, which has a lower squared error still.
- **More scores did not help.** Asking for all three refuses more than a third of the better answers, and letting a method claim any one of them lets every copy win something.
- **Two predictions about the rules were wrong.** The guard was expected to refuse a mildly blurred front against a sharp one in the wrong place, and did so only when it allowed 5 % in place of 10. Claiming any one score was expected to let three copies in four pass, and lets all of them.

So the bench keeps one deciding score, with these numbers beside it, and a win now needs [the margin](#results-margin). What is missing before a guard is added: a sentence that asks for the front, and a second record.

## 20. One Argo float: the depths it skipped and the salinity it lost

Two questions on one small record: float 4901707, in and around the Gulf Stream from September 2014 to November 2016 ([Argo 2000](https://doi.org/10.17882/42182)).
Of its 146 profiles, 131 have a full temperature from the surface to 2000 dbar, and 83 of those a good salinity: the sensor drifted, and the data centre rejected what came after.
The rung is `real_truth`, with a reservation: the float sends averages over 2 dbar, so its profiles are smoother than the water.
"Skill" is 1 − score / rival's score, on squared errors.
The limits and the predictions were written before any score was seen; what was added after the first run says so in the scenario file: eight draws in place of three, the last two variants on the salinity, and the share of the draws that more readings have to win.

### The depths between the readings

Each temperature profile is thinned to one reading in 17, every 34 dbar, which leaves the sixty levels of the sentence.
A natural cubic spline (`cubic_spline_interpolation`) and straight lines then give back the readings in between.
Every reading is the first one kept in turn, so nothing hangs on where the levels fall, and the float's life is scored in four stretches.

<!-- table: argo_missing_depths_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a spline, against straight lines | 0.009 | 0.009 | +0.028 | 3 of 4 | fail | pass | the sentence |
| the same, judged on the extremes it invents | 0.009 | 0.009 | +0.028 | 3 of 4 | pass | fail | strategy `cubic_spline_interpolation` |
| the upper 200 dbar, with the base of the mixed layer | 0.072 | 0.075 | +0.039 | 3 of 4 | fail | fail | strategy `cubic_spline_interpolation` |
| below 200 dbar | 0.002 | 0.002 | -0.015 | 1 of 4 | fail | pass | strategy `linear_interpolation` |
| ten levels in place of sixty | 0.062 | 0.080 | +0.226 | 4 of 4 | pass | fail | principle `sampling_adequacy` |
| the kept readings with an error of 0.1 °C | 0.017 | 0.015 | -0.122 | 0 of 4 | fail | fail | strategy `cubic_spline_interpolation` |
| against a curve that never leaves its two readings | 0.009 | 0.009 | -0.016 | 2 of 4 | fail | fail | strategy `cubic_spline_interpolation` |
<!-- end table -->

<!-- table: argo_missing_depths_v1 levels -->
| Variant | Error (°C) | The rival's (°C) | Readings put outside their two neighbours |
| --- | --- | --- | --- |
| a spline, against straight lines | 0.093 | 0.095 | 0.4 % |
| the same, judged on the extremes it invents | 0.093 | 0.095 | 0.4 % |
| the upper 200 dbar, with the base of the mixed layer | 0.269 | 0.274 | 3.8 % |
| below 200 dbar | 0.046 | 0.046 | 0.0 % |
| ten levels in place of sixty | 0.248 | 0.282 | 0.3 % |
| the kept readings with an error of 0.1 °C | 0.132 | 0.124 | 0.3 % |
| against a curve that never leaves its two readings | 0.093 | 0.093 | 0.4 % |
<!-- end table -->

- **The spline is hardly better than straight lines**: 3 % less squared error, in three of four stretches, which is within [the margin](#results-margin) and so counts as a tie. Most of the error of both is in the upper 200 dbar, a tenth of the readings.
- **The claim holds, and costs less than expected.** The spline does overshoot, by up to 0.7 °C, and in the upper 200 dbar it puts 4 % of the readings outside the two around them. Over the whole profile that is 0.4 %, and what it loses at a corner it wins back between the other levels near it. The gain in the upper 200 dbar, 4 %, is within the margin too.
- **A curve that never leaves its two readings does as well**, and invents no extremes. Where an extreme would matter, as for the depth of a mixed layer, it is the safer choice.
- **The spline earns its place when readings are few.** With ten levels in place of sixty it has 23 % less squared error than the lines, against the prediction: the thermocline is one long bend, and lines cut it.
- **It passes on the noise of its readings.** With an error of 0.1 °C on the kept ones, straight lines are better in every stretch.

### The salinity from the temperature

The 83 profiles with a good salinity are cut into three stretches of the float's life.
The salinity of each is estimated from temperature and pressure, by what 500 readings drawn from the other two taught, over eight draws.
The rival is a cubic polynomial in the same two numbers, fitted to the same readings.

<!-- table: argo_lost_salinity_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a Gaussian process, against a cubic polynomial | 0.025 | 0.013 | -0.965 | 1 of 3 | fail | pass | the sentence |
| the same, judged on its 90 % interval as well | 0.025 | 0.013 | -0.965 | 1 of 3 | fail | fail | principle `sampling_adequacy` |
| judged on its interval, random readings held out | 0.006 | 0.007 | +0.210 | 3 of 3 | fail | pass | principle `sampling_adequacy` |
| 2000 readings, against 500 | 0.020 | 0.025 | +0.188 | 3 of 3 | fail | fail | strategy `gaussian_process_regression` |
| 500 readings of 8 profiles, against 500 of all | 0.029 | 0.025 | -0.167 | 1 of 3 | fail | fail | principle `sampling_adequacy` |
| a length scale a tenth of the fitted one | 0.095 | 0.013 | -6.505 | 0 of 3 | fail | fail | strategy `gaussian_process_regression` |
| below 200 dbar | 0.001 | 0.002 | +0.605 | 3 of 3 | pass | pass | strategy `gaussian_process_regression` |
| the upper 200 dbar, judged on its interval as well | 0.238 | 0.106 | -1.235 | 1 of 3 | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

<!-- table: argo_lost_salinity_v1 salinity -->
| Variant | Error | The rival's | Draws won | Interval held | The rival's interval held |
| --- | --- | --- | --- | --- | --- |
| a Gaussian process, against a cubic polynomial | 0.157 | 0.112 | 58.3 % | 92.4 % | 93.1 % |
| the same, judged on its 90 % interval as well | 0.157 | 0.112 | 58.3 % | 92.4 % | 93.1 % |
| judged on its interval, random readings held out | 0.076 | 0.086 | 95.8 % | 95.8 % | 96.2 % |
| 2000 readings, against 500 | 0.142 | 0.157 | 33.3 % | 91.8 % | 92.4 % |
| 500 readings of 8 profiles, against 500 of all | 0.170 | 0.157 | 41.7 % | 86.7 % | 92.4 % |
| a length scale a tenth of the fitted one | 0.308 | 0.112 | 0.0 % | 94.0 % | 93.1 % |
| below 200 dbar | 0.029 | 0.045 | 95.8 % | 98.5 % | 98.9 % |
| the upper 200 dbar, judged on its interval as well | 0.488 | 0.326 | 54.2 % | 38.4 % | 41.6 % |
<!-- end table -->

- **Below 200 dbar the process is clearly better**, with 60 % less squared error and in all three stretches: temperature nearly fixes the salinity there, along a curve that one cubic for the whole column misses.
- **Above 200 dbar it is worse, and that decides the whole.** Near 18 °C the float crossed two waters, one fresher than the other. In the second stretch it met only the saltier one, while the other two had taught a mix of both, and the process, which follows what it was taught more closely, had about six times the squared error there.
- **The interval is right on average and wrong at every depth.** It holds 92 % of all readings, but 38 % in the upper 200 dbar and 98.5 % below. One noise is fitted for the whole column. An average over depth hides this, as an average over seasons did at Madrid.
- **The same method looks good when random readings are held out**: it wins in 23 of 24 draws, since every profile it is asked about is one it has partly seen. That is not the question of a lost sensor.
- **Four times the readings are not worth it**, for 64 times the work of the factorisation. They win by a twentieth in a third of the draws. The score over all draws looks better (+0.188), but that comes from the third that they win: a few draws where the 500 readings do badly decide it, so the share of draws won is the one to read. All 57 000 readings of two stretches would need a matrix of 26 GB.
- **The process is a gamble, and the polynomial is not.** The process wins in about half of the draws, and loses by far more than it wins.
- **Which profiles the readings come from matters too.** The same number of readings from 8 profiles does worse than from all, but not in every stretch.
- **Not tested:** a noise that changes with depth, and the place or the season as further inputs, which could tell the two waters apart. Those are the ones to try before a larger set of floats.

## 21. The monthly climate indices: a joint forecast, and what El Niño does to the globe

Two questions on five monthly series, 1950 to 2024: Niño 3.4, the NAO, the AO and the PDO from [NOAA's Physical Sciences Laboratory](https://psl.noaa.gov/data/climateindices/list/), and the global mean temperature, [NOAAGlobalTemp v6](https://doi.org/10.25921/rzxg-p717).
The rung is `real_truth`. "Skill" is 1 − score / rival's score, on squared errors.
The limits and the predictions were written before any score was seen. The variants added after the first run say so in the tables, and one rival was changed after it: the month read wrong was first set against a fit that had read it wrong too.

### All the indices three months ahead

Each period of fifteen years from 1965 on is forecast from every month before it.
Each index is its departure from the mean of its calendar month, divided by its spread, so the five count alike, and a score of 1 is one spread squared.
A linear inverse model fits the linear map that carries the five from one month to the next, and applies it three times.
The first rival keeps every index where it is. The second lets each fade at its own rate, and knows nothing of the others.

<!-- table: climate_indices_forecast_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all five, against each staying where it is | 1.062 | 1.332 | +0.203 | 4 of 4 | pass | pass | the sentence |
| all five, against each fading at its own rate | 1.062 | 0.924 | -0.149 | 1 of 4 | fail | pass | principle `reference_forecast` |
| Niño 3.4 alone, against fading | 0.569 | 0.545 | -0.044 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| the PDO alone, against fading | 0.859 | 0.714 | -0.203 | 1 of 4 | fail | pass | strategy `linear_inverse_model` |
| the global temperature alone, against fading | 1.454 | 0.947 | -0.535 | 1 of 4 | fail | pass | strategy `linear_inverse_model` |
| the NAO and the AO alone, against fading | 1.213 | 1.207 | -0.006 | 2 of 4 | fail | fail | strategy `linear_inverse_model` |
| Niño 3.4 from February, March and April, against fading | 0.674 | 0.622 | -0.084 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| a year ahead, against fading | 1.841 | 1.477 | -0.247 | 1 of 4 | fail | fail | strategy `linear_inverse_model` |
| one pattern of the five, against fading | 1.593 | 0.924 | -0.725 | 0 of 4 | fail | fail | strategy `linear_inverse_model` |
| five years to learn the rule from, against fading | 1.159 | 0.924 | -0.254 | 0 of 4 | fail | fail | principle `sampling_adequacy` |
| all five, the rule fitted over three months at once | 0.982 | 0.924 | -0.063 | 0 of 4 | fail | added later | strategy `linear_inverse_model` |
| the global temperature alone, by that rule | 1.057 | 0.947 | -0.116 | 1 of 4 | fail | added later | strategy `linear_inverse_model` |
| the PDO alone, by that rule | 0.769 | 0.714 | -0.078 | 1 of 4 | fail | added later | strategy `linear_inverse_model` |
| the four others, by the first rule | 0.964 | 0.918 | -0.050 | 0 of 4 | fail | added later | strategy `linear_inverse_model` |
| the four others, by a rule without the global temperature | 0.944 | 0.918 | -0.028 | 2 of 4 | fail | added later | strategy `linear_inverse_model` |
<!-- end table -->

- **It beats keeping the indices where they are by 20 %**, in every period.
- **It loses to indices that fade on their own**, against the prediction, as it did on the temperature maps of the Gulf Stream. A joint rule brought nothing at any of the leads and indices tried.
- **Fitting it from month to month is most of the loss.** One month of an index is noisy, and the rule takes that noise for a loss of memory, so what lasts fades too fast. Fitted over three months at once it loses by 6 % in place of 15 %, and by 12 % in place of 54 % on the global temperature, where it loses most.
- **The warming spoils the others a little.** The rule takes the climate to stay the same around its mean, and the global temperature moves away from the mean of the past. The four other indices lose 5 % by the rule that holds it, and 3 % by one without it.
- **The NAO and the AO cannot be forecast this way**: next to nothing of either lasts three months, so both methods all but forecast the mean.
- **Niño 3.4 is no better with the others beside it**, across spring or not.
- **Not tested:** a rule that changes with the season, the warming taken out first, and the maps of tropical temperature that such models are usually fitted to in place of one number.

### What moves the global temperature

The monthly temperature of 1970 to 2024 is fitted by least squares on a straight line in time and Niño 3.4 three months before.
Each of five periods is estimated from the months outside it. The rival is the straight line alone, and for three variants the same fit on the scenario's own months, where the variant has to gain 2 %, and by [the margin](#results-margin), to pass.

<!-- table: el_nino_and_global_temperature_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| warming and El Niño, against warming alone | 0.019 | 0.023 | +0.172 | 4 of 5 | pass | pass | the sentence |
| El Niño of the same month | 0.021 | 0.023 | +0.088 | 4 of 5 | fail | pass | strategy `ordinary_least_squares` |
| El Niño of a year before | 0.023 | 0.023 | +0.005 | 3 of 5 | fail | fail | strategy `ordinary_least_squares` |
| the two and a half years of Pinatubo left out, against the same fit with them | 0.016 | 0.018 | +0.085 | 3 of 5 | fail | fail | strategy `ordinary_least_squares` |
| one month read as -99.99, the file's sign for no value, against the fit without it | 0.077 | 0.019 | -2.969 | 0 of 5 | fail | fail | strategy `ordinary_least_squares` |
| the months since 1950, against the same fit since 1970 | 0.030 | 0.019 | -0.545 | 1 of 5 | fail | fail | strategy `ordinary_least_squares` |
| judged on its 90 % interval | 0.019 | 0.023 | +0.172 | 4 of 5 | pass | fail | strategy `ordinary_least_squares` |
| judged on its 90 % interval in the worst period | 0.019 | 0.023 | +0.172 | 4 of 5 | fail | added later | strategy `ordinary_least_squares` |
<!-- end table -->

<!-- table: el_nino_and_global_temperature_v1 warming -->
| Variant | Error (°C) | The rival's (°C) | Warming per decade (°C) | Per degree of Niño 3.4 (°C) | Interval held | In the worst period |
| --- | --- | --- | --- | --- | --- | --- |
| warming and El Niño, against warming alone | 0.139 | 0.153 | 0.184 | 0.085 | 86 % | 74 % |
| El Niño of the same month | 0.146 | 0.153 | 0.185 | 0.069 | 85 % | 75 % |
| El Niño of a year before | 0.153 | 0.153 | 0.189 | 0.031 | 87 % | 77 % |
| the two and a half years of Pinatubo left out, against the same fit with them | 0.127 | 0.133 | 0.182 | 0.094 | 87 % | 75 % |
| one month read as -99.99, the file's sign for no value, against the fit without it | 0.277 | 0.139 | 0.022 | 0.164 | 93 % | 74 % |
| the months since 1950, against the same fit since 1970 | 0.173 | 0.139 | 0.143 | 0.081 | 83 % | 62 % |
| judged on its 90 % interval | 0.139 | 0.153 | 0.184 | 0.085 | 86 % | 74 % |
| judged on its 90 % interval in the worst period | 0.139 | 0.153 | 0.184 | 0.085 | 86 % | 74 % |
<!-- end table -->

- **El Niño explains 17 % of the squared error the warming leaves**, in four of five periods: 0.085 °C for each degree of Niño 3.4, beside 0.18 °C a decade. The period it fails in is the nineties, with Pinatubo.
- **The globe follows with a delay.** With Niño 3.4 of the same month the gain is half as large and within [the margin](#results-margin), and with that of a year before it is nothing.
- **One eruption seems to pull the fit, but five periods cannot show it.** Without the two and a half years of Pinatubo the squared error elsewhere is 8 % smaller, and El Niño counts for a tenth more: the dust cooled the globe while Niño 3.4 was warm. The gain is 5 % on average and varies by 10 % between periods.
- **One wrong month ruins it.** The month is in the last period, so the four fits for the other periods learn from it: one −99.99 among some 500 months makes the squared error over all periods four times as large. In those four the interval grows so wide that it holds every month, which looks like caution and is an error.
- **The textbook interval looks right on average and is too sure in places.** It holds 86 % of the months, just inside the limits set before, against the prediction. In the worst period it holds 74 %. The misfits of two months in a row are alike (a correlation of 0.6), and the fit takes them as unrelated.
- **One line cannot follow the warming since 1950**: it was slower before about 1970, and the squared error is half as large again.
- **Not tested:** a column for volcanic dust, and a fit that gives an outlier less weight. Those are the ones to try next.

## 22. The Permian plumes: the same leak, the large leaks, and the leak seen again

Three questions on the methane plumes that aircraft saw over the Permian Basin. The first two use 3,067 on 31 days of [autumn 2019](https://doi.org/10.5281/zenodo.5610307), and 1,505 over the same basin in [July 2020, July 2021 and August 2021](https://doi.org/10.5281/zenodo.5606120); the third uses the [flights of spring 2024](https://doi.org/10.5281/zenodo.17862304), which also list the looks that saw nothing.
The rung is `real_truth`. "Skill" is 1 − score / rival's score.
The limits and the predictions were written before any score was seen, and a variant added after the first run says so in the tables.
The authors of the tables of 2019 to 2021 ask whoever uses them in research to contact them and to consider coauthorship.

### Which plumes come from the same source

Each quarter of the plumes, from west to east, is grouped by position alone; a source is never cut between two quarters.
Density clustering links the plumes that start within a radius of one another. The rival puts together the plumes of one square cell, averaged over where the grid starts.
The radius and the side of the cell are the ones that agree best with the authors on the other three quarters.
The agreement is the adjusted Rand index: 1 when both join the same pairs of plumes, 0 for chance. The score is one minus it, and a variant also needs an agreement of 0.8 to pass.

:::{warning}
The truth here is the authors' own name for the source of each plume, and it is not independent. The plumes of every source can be linked by steps of at most 149 m, so the names look to rest on a distance of 150 m themselves. They do not rest on it alone: inside the quarters, 152 pairs of plumes closer than that have different names. The test says how well position recovers their grouping, not how well it finds real leaks.
:::

<!-- table: same_leak_from_position_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one radius, against a grid | 0.036 | 0.105 | +0.657 | 4 of 4 | pass | pass | the sentence |
| the same groups, judged where sources are crowded | 0.039 | 0.115 | +0.662 | 4 of 4 | pass | fail | strategy `density_clustering` |
| the same groups, judged where they are sparse | 0.021 | 0.080 | +0.736 | 4 of 4 | pass | pass | strategy `density_clustering` |
| crowded places with a radius of their own, against the one radius | 0.038 | 0.039 | +0.019 | 2 of 4 | fail | pass | strategy `density_clustering` |
| a radius of 1,000 m, which suits a satellite | 0.371 | 0.105 | -2.538 | 0 of 4 | fail | fail | strategy `density_clustering` |
| a source needs five plumes, and the others stay alone | 0.211 | 0.105 | -1.009 | 0 of 4 | fail | fail | strategy `density_clustering` |
| the flights of 2020 and of 2021, with the radius of 2019 | 0.023 | 0.083 | +0.722 | 2 of 2 | pass | pass | the sentence |
<!-- end table -->

<!-- table: same_leak_from_position_v1 groups -->
| Variant | Agreement | The rival's | Sources found whole | By the rival | Radius (m) |
| --- | --- | --- | --- | --- | --- |
| one radius, against a grid | 0.96 | 0.90 | 92 % | 76 % | 100 to 125 |
| the same groups, judged where sources are crowded | 0.96 | 0.88 | 88 % | 68 % | 100 to 125 |
| the same groups, judged where they are sparse | 0.98 | 0.92 | 95 % | 81 % | 100 to 125 |
| crowded places with a radius of their own, against the one radius | 0.96 | 0.96 | 86 % | 88 % | 100 to 125 |
| a radius of 1,000 m, which suits a satellite | 0.63 | 0.90 | 56 % | 76 % | 1000 |
| a source needs five plumes, and the others stay alone | 0.79 | 0.90 | 15 % | 76 % | 100 to 125 |
| the flights of 2020 and of 2021, with the radius of 2019 | 0.98 | 0.92 | 95 % | 85 % | 125 |
<!-- end table -->

- **Linking by distance beats a grid**, in every quarter: of the sources seen more than once, it finds 92 % whole, and the grid 76 %. A grid cuts in two the sources on the edge of a cell, and joins neighbours in the middle of one.
- **The radius carries over.** The 125 m chosen on 2019 does as well on the flights of 2020 and 2021.
- **Crowded places are harder, but not by much**, against the prediction: 88 % of the sources whole, against 95 % in sparse ones. The claim that one radius cannot serve both was not confirmed. A radius chosen for crowded places alone is a tie: the index gains 0.001, and fewer sources are found whole.
- **A test on these names cannot settle that claim**, because one distance looks to be part of how they were made. It takes a truth from the ground, such as a map of the well pads.
- **The radius belongs to the instrument.** At 1,000 m, which suits a satellite, the method does worse than the grid.
- **Asking for five plumes loses most sources**, since two thirds of them were seen once.

### How big the large leaks are

Each source counts once in 2019 and once in each later campaign, with its rate the first time it was seen then.
A generalised Pareto distribution is fitted to the 482 of 2019 above 600 kg/h, and judged on the 145 of the three later campaigns. The rival is a lognormal cut off at the same rate.
The score is exp(−mean log p) in kg/h, the range of sizes the fit spreads its bet over, so a skill of 0.02 makes each leak 2 % more likely on average. Anything less counts as a tie, and as a fail.
For the fits to ten or twenty leaks, each score is the middle one of 200 draws, and the skill compares the two middles.
One thing changed after the first run: 2019 is judged a third of the basin at a time, where the first run used quarters. The verdict was the same.

<!-- table: large_leak_sizes_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leaks above 600 kg/h, against a lognormal cut off there | 1652.331 | 1648.808 | -0.002 | 1 of 3 | fail | fail | the sentence |
| the same, against an exponential | 1652.331 | 1771.197 | +0.067 | 3 of 3 | pass | pass | strategy `maximum_likelihood` |
| leaks of every size, against a lognormal | 1030.999 | 973.142 | -0.059 | 0 of 3 | fail | fail | strategy `maximum_likelihood` |
| leaks above 1,000 kg/h | 2546.868 | 2548.638 | +0.001 | 2 of 3 | fail | fail | principle `sampling_adequacy` |
| the mean rate of each source in place of its first | 1574.162 | 1572.709 | -0.001 | 1 of 3 | fail | fail | strategy `maximum_likelihood` |
| only the plumes of the aircraft that flew later | 1618.331 | 1615.718 | -0.002 | 1 of 3 | fail | fail | principle `sampling_adequacy` |
| judged on 2019 itself, a third of the basin at a time | 2227.623 | 2226.933 | -0.000 | 0 of 3 | fail | fail | the sentence |
| fitted to ten of the leaks, the middle of 200 draws | 1831.317 | 1764.293 | -0.038 | 0 of 3 | fail | fail | principle `sampling_adequacy` |
| fitted to twenty of the leaks, the middle of 200 draws | 1699.625 | 1677.971 | -0.013 | 0 of 3 | fail | added later | principle `sampling_adequacy` |
<!-- end table -->

<!-- table: large_leak_sizes_v1 sizes -->
| Variant | Leaks fitted | Leaks judged | Shape | Expected above 1,800 kg/h | By the rival | Found | Fits with no maximum | Of the rival's | Fits that rule a leak out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| leaks above 600 kg/h, against a lognormal cut off there | 482 | 145 | 0.40 | 20 % | 21 % | 18 % | 0 % | 0 % | 0 % |
| the same, against an exponential | 482 | 145 | 0.40 | 20 % | 26 % | 18 % | 0 % | 0 % | 0 % |
| leaks of every size, against a lognormal | 1756 | 1020 | 0.20 | 6 % | 5 % | 3 % | 0 % | 0 % | 0 % |
| leaks above 1,000 kg/h | 256 | 58 | 0.41 | 38 % | 38 % | 45 % | 0 % | 0 % | 0 % |
| the mean rate of each source in place of its first | 473 | 150 | 0.39 | 19 % | 19 % | 16 % | 0 % | 0 % | 0 % |
| only the plumes of the aircraft that flew later | 183 | 145 | 0.43 | 15 % | 15 % | 18 % | 0 % | 0 % | 0 % |
| judged on 2019 itself, a third of the basin at a time | 321 | 482 | 0.42 | 20 % | 20 % | 22 % | 0 % | 0 % | 0 % |
| fitted to ten of the leaks, the middle of 200 draws | 10 | 145 | 0.10 | 22 % | 20 % | 18 % | 20 % | 12 % | 30 % |
| fitted to twenty of the leaks, the middle of 200 draws | 20 | 145 | 0.33 | 20 % | 20 % | 18 % | 1 % | 8 % | 6 % |
<!-- end table -->

- **The heavy tail and the lognormal tie**, as predicted: on the later campaigns, above a higher threshold, for one kind of aircraft, and inside 2019 itself. These flights cannot tell the two apart.
- **The tail is heavy, though**: against an exponential, the Pareto makes each leak 7 % more likely.
- **The claim holds for a few leaks.** Fitted to ten, one fit in five has no maximum among the shapes above −1, the only ones allowed: the likelihood is highest at the edge, where the largest leak seen is the largest there can be. With twenty that is one in a hundred, and with all of them it does not happen.
- **More of those fits are unusable than that.** Three in ten of the fits to ten leaks, and 6 % of the fits to twenty, end below a leak seen later and so call it impossible. Their score is infinite, which the middle of the draws does not show.
- **The lognormal is not safe either.** Fitted to ten or to twenty leaks, about one fit in ten has no maximum: it drifts towards a power law.
- **With no threshold the Pareto loses**, by 6 %.
- **Not tested:** the error of each rate, about a third of its value, which widens the sizes seen, and the leaks that no flight saw.

### Whether a leak seen once is seen again

An aircraft saw a plume at a source. Will the next look at that source see one too, given the hours in between?
[Cusworth et al. (2026)](https://doi.org/10.1038/s41467-026-68804-7) used these flights, 30 April to 17 May 2024, to bound how long each leak lasts. The question and the method here are ours, not theirs.

The method is a source that switches on and off at random and keeps its state for a memory T, with some plumes missed while it is on. The chance of a second sighting after r hours is p[π + (1 − π)e^(−r/T)], with p the chance of seeing a source that is on and π the share of the time it is on.
Its rival gives every look the same chance, at any wait.
The score is the squared error of the chance (the Brier score), over the 1,028 looks that follow a sighting. Each quarter of the basin, from west to east, is judged with everything fitted on the other three.
Only looks that follow a sighting count, because a source is in the file only if it was seen at least once. They come from 379 of its sources.
Three in ten of them come within an hour of the sighting, most a few minutes after it, which may be two passes of one flight.

<!-- table: leak_seen_again_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| an on-off source, some of whose plumes are missed | 0.214 | 0.221 | +0.033 | 4 of 4 | pass | pass | the sentence |
| an S-shaped curve of the wait | 0.214 | 0.221 | +0.031 | 4 of 4 | pass | pass | the sentence |
| the on-off source against the S-shaped curve | 0.214 | 0.214 | +0.002 | 3 of 4 | fail | fail | strategy `two_state_markov_chain` |
| the on-off source against each leak's own share of sightings so far | 0.214 | 0.208 | -0.028 | 0 of 4 | fail | fail | strategy `two_state_markov_chain` |
| an on-off source whose plume is seen whenever it is on | 0.218 | 0.221 | +0.015 | 4 of 4 | pass | fail | strategy `two_state_markov_chain` |
| fitted to waits under six hours, used at any wait | 0.253 | 0.221 | -0.143 | 1 of 4 | fail | fail | strategy `two_state_markov_chain` |
| the plumes grouped within 500 m instead of 250 m | 0.213 | 0.220 | +0.032 | 3 of 4 | pass | pass | the sentence |
| the on-off source, on quarters from south to north | 0.214 | 0.222 | +0.034 | 4 of 4 | pass | added later | the sentence |
| only looks half an hour apart or more | 0.226 | 0.232 | +0.026 | 4 of 4 | pass | added later | the sentence |
<!-- end table -->

<!-- table: leak_seen_again_v1 waits -->
| Wait | Looks | Seen again | an on-off source, some of whose plumes are missed | an S-shaped curve of the wait | an on-off source whose plume is seen whenever it is on | fitted to waits under six hours, used at any wait |
| --- | --- | --- | --- | --- | --- | --- |
| up to 1 h | 306 | 76 % | 77 % | 78 % | 75 % | 76 % |
| 1 to 6 h | 237 | 75 % | 75 % | 71 % | 64 % | 75 % |
| 6 to 48 h | 154 | 64 % | 60 % | 61 % | 63 % | 59 % |
| over 48 h | 331 | 55 % | 57 % | 58 % | 64 % | 30 % |
<!-- end table -->

<!-- table: leak_seen_again_v1 switching -->
| Variant | Seen while on | Share of the time on | Memory (h) |
| --- | --- | --- | --- |
| an on-off source, some of whose plumes are missed | 75 % to 79 % | 71 % to 76 % | 15 to 28 |
| an on-off source whose plume is seen whenever it is on | 100 % | 63 % to 65 % | 0.14 to 0.17 |
| fitted to waits under six hours, used at any wait | 74 % to 79 % | 1 % to 100 % | 56 to 1000 |
| the plumes grouped within 500 m instead of 250 m | 75 % to 80 % | 71 % to 76 % | 13 to 24 |
| only looks half an hour apart or more | 77 % to 100 % | 55 % to 72 % | 2.4 to 27 |
<!-- end table -->

- **The wait helps, a little**: 3 % less error than one chance for every wait, in all four quarters. It holds with the basin cut from south to north, and without the looks less than half an hour apart.
- **The chance falls slowly.** It is about three in four within six hours, and still more than half after two days or more. The fitted memory is 15 to 28 hours.
- **One leak's own record is worth more than the wait.** The share of sightings each source had so far, pulled towards the usual share, beats the on-off source by 3 %. Leaks differ from one another, and one pair of rates for all of them cannot say so. A method that uses both is the next thing to try.
- **An S-shaped curve does as well**, so these scores do not show that leaks switch on and off. What the on-off source adds is numbers with a meaning.
- **Plumes look to be missed, but that rests on the looks minutes apart.** Without them the fit no longer settles whether a leak that is on is always seen: the chance runs from 77 % to 100 %, and the memory from 2 to 27 hours.
- **A chain that never misses does worse, not badly.** With no misses allowed, the memory shrinks to about ten minutes and the curve is flat after the first hour. It still beats one chance for all, against the prediction, with half the gain.
- **Six hours cannot tell of days.** Fitted to the short waits alone, the search runs to its limits, 1 % and 100 % for the share of the time on and 1,000 hours for the memory: the looks do not settle either. The forecast is worse than one chance for all.

:::{warning}
The 71 % to 76 % of the time on is not the share for the leaks of the basin. A look counts only after a sighting, so the leaks that are on most give the most looks, and leaks never seen give none.
"Missed" also covers a leak that was too weak to see at that moment.
:::

### When a river begins to rise

The Kikuletwa in northern Tanzania has a sensor that reads its level about once an hour, from April 2022 to April 2023 ([Mdegela et al. 2023](https://doi.org/10.1016/j.dib.2023.109395)).
How soon after the water begins to rise can an alarm say so?

The method adds up how far each reading stands above the usual level, the median of the last day, in units of the river's usual spread. It raises an alarm when the sum passes a limit ([Page 1954](https://doi.org/10.1093/biomet/41.1-2.100), known as CUSUM).
Its rival is an alarm at one fixed level.
A marine heatwave poses the same choice: count how long and how far the sea has been warmer than usual, or wait until it passes a set temperature.

The start of each rise is told afterwards, from its crest. There are 13 rises of 0.3 m or more, and one more is left out because the sensor was silent on its way up.
The score is the hours lost for each rise: from its start to the alarm, 12 if none came before the crest, plus 12 for each false alarm, shared out over the rises.
The record is cut into four stretches with three or four rises each, and each is judged with the settings chosen on the other three.

<!-- table: river_begins_to_rise_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the sum of departures from the last day's level | 12.926 | 12.003 | -0.077 | 1 of 4 | fail | pass | the sentence |
| the sum, against a set height above the last day's level | 12.926 | 10.544 | -0.226 | 1 of 4 | fail | fail | strategy `cusum_change_point` |
| the sum, with one usual level for the whole year | 14.769 | 12.003 | -0.230 | 1 of 4 | fail | fail | strategy `cusum_change_point` |
| the sum, with the textbook limit of 5 spreads | 16.312 | 12.003 | -0.359 | 1 of 4 | fail | fail | strategy `cusum_change_point` |
| the Kikavu, whose sensor gives false echoes | 18.857 | 13.714 | -0.375 | 1 of 4 | fail | fail | the sentence |
| the usual level from the last two days | 14.925 | 12.003 | -0.243 | 2 of 4 | fail | pass | the sentence |
| a false alarm costs 4 hours instead of 12 | 8.927 | 10.234 | +0.128 | 3 of 4 | fail | pass | the sentence |
| a false alarm costs 24 hours instead of 12 | 17.619 | 9.772 | -0.803 | 2 of 4 | fail | pass | the sentence |
| only rises of half a metre or more count | 16.731 | 12.549 | -0.333 | 0 of 4 | fail | pass | the sentence |
| the sum, against no alarm at all | 12.926 | 12.000 | -0.077 | 3 of 4 | fail | added later | the sentence |
| a reading counts once the next one is as high | 8.697 | 10.080 | +0.137 | 3 of 4 | fail | added later | strategy `cusum_change_point` |
| false alarms at 4 hours, against a set height above the last day's level | 8.927 | 6.388 | -0.397 | 1 of 4 | fail | added later | strategy `cusum_change_point` |
<!-- end table -->

<!-- table: river_begins_to_rise_v1 alarms -->
| Variant | Rises | Caught, method | False alarms, method | After the start (h), method | Setting, method | Caught, rival | False alarms, rival | After the start (h), rival | Setting, rival |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the sum of departures from the last day's level | 13 | 8 | 5 | 7.3 | 10 to 50.1 | 8 | 5 | 5.8 | 2.5 to 3.05 |
| the sum, against a set height above the last day's level | 13 | 8 | 5 | 7.3 | 10 to 50.1 | 11 | 5 | 5.7 | 0.44 to 0.6 |
| the sum, with one usual level for the whole year | 13 | 0 | 3 |  | 100 to 631 | 8 | 5 | 5.8 | 2.5 to 3.05 |
| the sum, with the textbook limit of 5 spreads | 13 | 12 | 14 | 2.7 | 5 | 8 | 5 | 5.8 | 2.5 to 3.05 |
| the Kikavu, whose sensor gives false echoes | 7 | 1 | 4 | 32.1 | 158 to 1e+03 | 0 | 1 |  | 1.4 to 1.5 |
| the usual level from the last two days | 13 | 9 | 8 | 6.7 | 1.58 to 50.1 | 8 | 5 | 5.8 | 2.5 to 3.05 |
| a false alarm costs 4 hours instead of 12 | 13 | 12 | 16 | 3.3 | 2.51 to 15.8 | 6 | 5 | 6.5 | 2.25 to 3.05 |
| a false alarm costs 24 hours instead of 12 | 13 | 8 | 5 | 7.4 | 12.6 to 50.1 | 7 | 1 | 5.9 | 2.65 to 3.05 |
| only rises of half a metre or more count | 11 | 4 | 6 | 9.5 | 10 to 126 | 8 | 6 | 5.0 | 2.5 to 2.7 |
| the sum, against no alarm at all | 13 | 8 | 5 | 7.3 | 10 to 50.1 | 0 | 0 |  |  |
| a reading counts once the next one is as high | 13 | 10 | 2 | 5.3 | 10 to 20 | 7 | 3 | 3.3 | 2.35 to 2.7 |
| false alarms at 4 hours, against a set height above the last day's level | 13 | 12 | 16 | 3.3 | 2.51 to 15.8 | 13 | 13 | 2.4 | 0.12 to 0.16 |
<!-- end table -->

The settings are those of the four stretches, from the lowest to the highest: the sum's limit in usual spreads, and the rival's height in metres.

- **The claim fails here.** We expected the sum to win and it loses, narrowly: it catches as many rises as the fixed level, with as many false alarms, and later.
- **At this price neither beats silence.** No alarm at all loses 12 hours for each rise, and neither rule does better than that.
- **The rises are steep for a sum.** Half of them go from low to crest in four hours or less, and the river is read once an hour. A sum needs several high readings, and by then the water is nearly at its crest.
- **The usual level seems to help more than the sum.** An alarm on the height above the last day needs one reading. It loses fewer hours than the sum at both prices, and catches all 13 rises when a false alarm costs 4 hours.
- **Two high readings in a row are what the sum wants.** Some of its false alarms are echoes of the sensor: one reading more than a metre too high, with ordinary ones before and after it. When a reading counts only once the next one is as high, the sum goes from five false alarms to two, and loses 8.7 hours for each rise. No other rule we ran at this price loses fewer. We tried this after seeing the first results, and only the sum and the fixed level had the help.
- **None of these gains is a win.** By our rule a gain has to be larger than its spread between the four stretches, and none is: not that of the sum with two readings, not that of the sum over the fixed level when false alarms are cheap, and not that of the height over the sum.
- **The limit is hard to choose.** With about ten rises to learn from, it lands anywhere from 10 to 50. The textbook limit of 5 gives 14 false alarms.
- **The second gauge is no test.** The level of the Kikavu jumps by two metres or more 17 times from one reading to the next, and each time it falls back within three readings. These are false echoes, and they pass any limit that a flood passes.
- **Not tested:** other seasons. All rises but one fall between 16 April and 11 June 2022, so this is one rainy season and not a year of floods.
- **Tried after the first run**, and marked so in the table: silence, two readings in a row, and the height above the last day at the lower price.

## 23. The Florida Current again: the days ahead

One question on the daily transport of section 12: what to expect one to ten days ahead, from an average that gives each older reading less weight (exponential smoothing).
It is made on every day with a reading, and is the same for every day ahead.
The rung is `real_truth`. The score is the squared error in Sv², and "skill" is 1 − score / rival's score. A gain under 2 % is a tie, and counts as a fail.
Four periods (2001 to 2005, 2006 to 2010, 2011 to 2015, 2016 to 2022) are forecast from the years before each one, which also choose the weight.
The rival repeats the last reading. The limits and the predictions were written before any score was seen, and a variant added after the first run says so in the table.

<!-- table: florida_current_days_ahead_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one to ten days ahead | 8.590 | 9.317 | +0.078 | 4 of 4 | pass | pass | the sentence |
| tomorrow alone, with a weight of its own | 1.563 | 1.563 | +0.000 | 0 of 4 | fail | fail | strategy `exponential_smoothing` |
| the tenth day alone, with a weight of its own | 10.658 | 13.332 | +0.201 | 4 of 4 | pass | pass | strategy `exponential_smoothing` |
| the thirtieth day alone, with a weight of its own | 12.926 | 18.811 | +0.313 | 4 of 4 | pass | pass | strategy `exponential_smoothing` |
| against a departure from the season that fades | 8.590 | 6.992 | -0.228 | 0 of 4 | fail | fail | principle `reference_forecast` |
| the average of the departures from the season, against one that fades | 8.542 | 6.992 | -0.222 | 0 of 4 | fail | added later | principle `reference_forecast` |
| the same average, fading as well | 6.996 | 6.992 | -0.000 | 0 of 4 | fail | added later | principle `reference_forecast` |
| against the season alone | 8.590 | 10.739 | +0.200 | 4 of 4 | pass | pass | principle `reference_forecast` |
| a memory of ten days, the entry's own setting | 8.714 | 9.317 | +0.065 | 4 of 4 | pass | pass | strategy `exponential_smoothing` |
| a memory of a hundred days | 10.976 | 9.317 | -0.178 | 0 of 4 | fail | fail | strategy `exponential_smoothing` |
<!-- end table -->

<!-- table: florida_current_days_ahead_v1 days_ahead -->
| Variant | Typical error (Sv) | The rival's | Weight on the newest | Season late by (days) | First day ahead won | Days ahead won | Lost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one to ten days ahead | 2.93 | 3.05 | 0.2 | 4 | 4 | 7 of 10 | 2 |
| tomorrow alone, with a weight of its own | 1.25 | 1.25 | 1 | 0 | none | 0 of 1 | 0 |
| the tenth day alone, with a weight of its own | 3.26 | 3.65 | 0.1 | 9 | 10 | 1 of 1 | 0 |
| the thirtieth day alone, with a weight of its own | 3.60 | 4.34 | 0.01 | 58 | 30 | 1 of 1 | 0 |
| against a departure from the season that fades | 2.93 | 2.64 | 0.2 | 4 | none | 0 of 10 | 10 |
| the average of the departures from the season, against one that fades | 2.92 | 2.64 | 0.15 to 0.2 | 0 | none | 0 of 10 | 10 |
| the same average, fading as well | 2.64 | 2.64 | 0.9 to 1 | 0 | none | 0 of 10 | 0 |
| against the season alone | 2.93 | 3.28 | 0.2 | 4 | 1 | 8 of 10 | 1 |
| a memory of ten days, the entry's own setting | 2.95 | 3.05 | 0.1 | 9 | 4 | 7 of 10 | 3 |
| a memory of a hundred days | 3.31 | 3.05 | 0.01 | 58 | 7 | 4 of 10 | 5 |
<!-- end table -->

- **The average helps from the fourth day on.** Over one to ten days it takes 8 % off the squared error, in every period. The last reading is the better forecast for the first two days, and the third is a tie. For tomorrow alone, the best average is the last reading itself.
- **The further ahead, the longer the memory and the larger the gain:** 20 % on the tenth day, with a weight of 0.1, and 31 % on the thirtieth, with 0.01. That is the longest memory tried, and every period chose it, so a longer one may gain more.
- **It loses to a departure that fades**, as predicted: 23 % more squared error, in every period. That rival returns to the season as the days pass, and starts from the last reading.
- **What the average lacks is the fading.** Taking the season out first does not rescue it. Letting it fade as well makes a tie, and then the best weight on the newest reading is 0.9 to 1: once a forecast fades, averaging adds nothing.
- **It lags, as claimed.** Over the whole record, the yearly wave of the average comes 9 days late with a memory of ten days, and 58 days late with a memory of a hundred. A wave turns back before a memory that long has caught up, so there the lag is shorter than the memory.
- **All eight predictions held**, and the two variants added after the first run are marked. The season was first stated as the mean of the calendar month, and became two waves a year before any score was seen.
- **What flatters the last reading:** NOAA's files mark some days "estimated without filter", so the others are filtered over several days. Two days in a row then share something, and tomorrow looks easier than it is.
- **Not tested:** the error of each forecast, which this average does not give.

## 24. The height of the sea in the Gulf Stream: currents, temperature and holes

Three questions on one box, 33 to 43° N and 55 to 65° W, in 2018 and 2019: do the currents that the sea's height gives match drifting buoys, do they carry the temperature to where it will be, and does temperature help to fill holes in the height?
The height is NOAA CoastWatch's daily map from several radar altimeters, on a quarter degree. The temperature is the daily product of section 19, on the same cells.
The rung is `real_truth`, with the reservation of section 19: both maps are interpolated, so they are smoother than the sea.
"Skill" is 1 − score / rival's score, on squared errors. The two years are cut into eight seasons, and "parts won" counts them.
The predictions were written before any score was seen, and a variant added after the first run says so in the table. So were the limits of the first two questions; the third changed its limit and some settings after its first run, as told there.

### Height into currents

The slope of the height gives a current by geostrophy (`f_plane_geostrophy`). The height is a departure from a mean, so the current is too, and both sides of the comparison get the mean current of the place, which the product takes from an older mean height of the sea.
The truth is the distance each of 69 buoys made good in a day. The rival is the mean current alone. A pass needs a gain of a tenth.

<!-- table: currents_seen_by_buoys_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the day's height, against the mean current of the place | 0.120 | 0.212 | +0.433 | 8 of 8 | pass | pass | the sentence |
| only buoys that still have their drogue | 0.125 | 0.228 | +0.453 | 8 of 8 | pass | pass | strategy `f_plane_geostrophy` |
| only buoys that lost it, which the wind pushes | 0.118 | 0.204 | +0.422 | 8 of 8 | pass | pass | strategy `f_plane_geostrophy` |
| the buoys' current over six hours, tides and all | 0.153 | 0.266 | +0.425 | 8 of 8 | pass | pass | strategy `f_plane_geostrophy` |
| the tenth of the days when the buoy was fastest | 0.354 | 1.003 | +0.647 | 8 of 8 | pass | pass | strategy `f_plane_geostrophy` |
| the tenth of the days when the height says the current is fastest | 0.368 | 0.769 | +0.522 | 8 of 8 | pass | added later | strategy `f_plane_geostrophy` |
| the height of ten days before | 0.305 | 0.213 | -0.432 | 0 of 8 | fail | fail | principle `reference_forecast` |
| the height of thirty days before | 0.426 | 0.216 | -0.977 | 0 of 8 | fail | fail | principle `reference_forecast` |
| the day's height alone, with no mean current | 0.145 | 0.212 | +0.317 | 8 of 8 | pass | pass | the sentence |
<!-- end table -->

<!-- table: currents_seen_by_buoys_v1 buoys -->
| Variant | Cases | Buoys | Typical error (m/s) | The mean current's | Correlation | Buoy per unit of height's current |
| --- | --- | --- | --- | --- | --- | --- |
| the day's height, against the mean current of the place | 5,754 | 69 | 0.35 | 0.46 | 0.70 | 0.74 |
| only buoys that still have their drogue | 1,977 | 32 | 0.35 | 0.48 | 0.73 | 0.72 |
| only buoys that lost it, which the wind pushes | 3,777 | 49 | 0.34 | 0.45 | 0.69 | 0.75 |
| the buoys' current over six hours, tides and all | 23,731 | 70 | 0.39 | 0.52 | 0.68 | 0.79 |
| the tenth of the days when the buoy was fastest | 576 | 59 | 0.59 | 1.00 | 0.79 | 1.00 |
| the tenth of the days when the height says the current is fastest | 576 | 58 | 0.61 | 0.88 | 0.77 | 0.72 |
| the height of ten days before | 5,695 | 68 | 0.55 | 0.46 | 0.31 | 0.30 |
| the height of thirty days before | 5,569 | 68 | 0.65 | 0.46 | 0.07 | 0.07 |
| the day's height alone, with no mean current | 5,754 | 69 | 0.38 | 0.46 | 0.70 | 0.74 |
<!-- end table -->

- **The claim holds up well: the day's height takes 43 % off the squared error**, in all eight seasons. A typical error falls from 0.46 to 0.35 m/s.
- **It helps more where the current is strong.** On the tenth of the days when the height says the current is fastest, it takes off 52 %. Choosing the days by the buoy's own speed gives 65 %, but that looks at the answer.
- **The height has to be of the day.** A map ten days old is worse than no map, and one thirty days old says almost nothing.
- **Buoys that lost their drogue, the sail that holds them in the water, agree almost as well** as those that kept it: 42 % against 45 %. The push of the wind is small beside these currents.
- **Faster motion is left out, as the entry says.** Over six hours instead of a day the buoys also feel the tides and the turning after a change of wind, and the typical error grows from 0.35 to 0.39 m/s.
- **The height says more than the buoys do:** for each m/s of its departure the buoys show 0.74. Errors in the map alone would do that, so it is no proof that the currents are too strong.
- **A buoy is not quite independent of the mean current**, which was made with buoys of earlier years. It is independent of the daily height.
- **All eight predictions held**, and one variant was added after a review.

### The temperature the currents carry

Each day's temperature map is moved for three days with the current of its first day, in steps of six hours (`semi_lagrangian_advection`), and compared with the map that came. The rival is the map as it was.
Cells within a degree of the edge are not scored, since the water there came from outside.

<!-- table: temperature_carried_three_days_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| moved with the currents, against the map as it is | 1.598 | 0.743 | -1.151 | 0 of 8 | fail | pass | the sentence |
| the same, scored on the steepest tenth | 5.455 | 2.188 | -1.493 | 0 of 8 | fail | pass | strategy `semi_lagrangian_advection` |
| against a departure from the season that fades at each cell's own rate | 1.598 | 0.650 | -1.458 | 0 of 8 | fail | fail | principle `reference_forecast` |
| the season kept in place, and only the departure moved | 1.470 | 0.714 | -1.057 | 0 of 8 | fail | pass | the sentence |
| one step of three days | 3.621 | 0.743 | -3.874 | 0 of 8 | fail | fail | strategy `semi_lagrangian_advection` |
| steps of one hour, judged on how steep the front stays | 1.685 | 0.743 | -1.268 | 0 of 8 | pass | pass | strategy `semi_lagrangian_advection` |
| the mean current, with nothing from the day's height | 1.213 | 0.743 | -0.633 | 0 of 8 | fail | fail | the sentence |
| ten days ahead, with the currents of the first day | 5.648 | 2.206 | -1.561 | 0 of 8 | fail | fail | principle `reference_forecast` |
| the height of each day on the way, which a forecast does not have | 1.543 | 0.743 | -1.077 | 0 of 8 | fail | pass | strategy `semi_lagrangian_advection` |
| the same currents, turned round | 1.705 | 0.743 | -1.295 | 0 of 8 | fail | added later | principle `reference_forecast` |
| only the share of the move that did best in the other seasons | 0.700 | 0.743 | +0.058 | 8 of 8 | pass | added later | strategy `semi_lagrangian_advection` |
| the same share, learned for the currents turned round | 0.723 | 0.743 | +0.027 | 8 of 8 | pass | added later | principle `reference_forecast` |
| checked against a satellite's own readings | 1.882 | 1.509 | -0.247 | 0 of 8 | fail | added later | the sentence |
<!-- end table -->

<!-- table: temperature_carried_three_days_v1 degrees -->
| Variant | Error (°C) | The rival's (°C) | Slope kept along the front | The rival's |
| --- | --- | --- | --- | --- |
| moved with the currents, against the map as it is | 1.26 | 0.86 | 99 % | 86 % |
| the same, scored on the steepest tenth | 2.34 | 1.48 | 99 % | 86 % |
| against a departure from the season that fades at each cell's own rate | 1.26 | 0.81 | 99 % | 73 % |
| the season kept in place, and only the departure moved | 1.21 | 0.85 | 86 % | 86 % |
| one step of three days | 1.90 | 0.86 | 109 % | 86 % |
| steps of one hour, judged on how steep the front stays | 1.30 | 0.86 | 105 % | 86 % |
| the mean current, with nothing from the day's height | 1.10 | 0.86 | 78 % | 86 % |
| ten days ahead, with the currents of the first day | 2.38 | 1.49 | 126 % | 69 % |
| the height of each day on the way, which a forecast does not have | 1.24 | 0.86 | 99 % | 86 % |
| the same currents, turned round | 1.31 | 0.86 | 80 % | 86 % |
| only the share of the move that did best in the other seasons | 0.84 | 0.86 | 84 % | 86 % |
| the same share, learned for the currents turned round | 0.85 | 0.86 | 82 % | 86 % |
| checked against a satellite's own readings | 1.37 | 1.23 | 99 % | 86 % |
<!-- end table -->

- **Moving the map makes it worse, against the prediction:** the squared error more than doubles, in all eight seasons, from 0.86 to 1.26 °C. Along the front it costs the most.
- **The currents themselves are not the mistake**: they are the ones that match the buoys above. But a typical error of 0.35 m/s, if it lasts, is 90 km in three days, and the front changes by 6.6 °C over 100 km. The front itself stays nearly where it is, while the water runs along it.
- **Only a fifth of the move does any good.** The share that does best in the other seasons is 18 %, and with it the forecast wins by 6 %, in all eight. Turned round, the same currents win by 3 % that way, so about half of the gain is only from blurring the map.
- **It is not that the height is out of date.** With the height of each day on the way, which no forecast has, it still loses.
- **It is not only the smooth product.** Checked against the satellite's own readings, under a clear sky, it loses by 25 %.
- **The claim about steps is not settled here.** The entry says many small steps blur more than a few large ones. Hourly steps leave the front as steep as it was (105 %), and so do steps of six hours (99 %): the stirring steepens it as much as the interpolation blurs it. One step of three days is far worse than either, because water turns in an eddy and a straight line does not.
- **Four predictions of the nine did not hold**, all for the same reason, and one of the four variants added later did the opposite of what was expected.
- **Not tested:** the heat the sea gains and loses on the way, and a model that corrects the currents with the temperature it sees.

### Holes in the height, with the help of temperature

Eight square holes of three degrees, each lasting twenty days, are cut into the height of every season, at random and four times over. They are filled from the leading patterns of the season (`eof_reconstruction`), once from the height alone, which is the rival, and once from the patterns the height shares with the temperature of the same days, which has no holes.
The number of patterns is the one that best fills a second set of such holes. A pass needs a gain of a tenth.

<!-- table: height_helped_by_temperature_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| patterns shared with temperature, against the height's own | 0.060 | 0.062 | +0.024 | 5 of 8 | fail | pass | the sentence |
| the temperature of 45 days later, which knows nothing of the day | 0.061 | 0.062 | +0.015 | 3 of 8 | fail | fail | principle `reference_forecast` |
| the temperature given a third of the weight | 0.062 | 0.062 | +0.002 | 6 of 8 | fail | pass | the sentence |
| only the two summers | 0.055 | 0.056 | +0.004 | 1 of 2 | fail | fail | the sentence |
| against a straight line in time at each cell | 0.060 | 0.032 | -0.871 | 0 of 8 | fail | fail | strategy `linear_interpolation` |
| holes that last sixty days, against the same line | 0.091 | 0.069 | -0.317 | 1 of 8 | fail | pass | strategy `linear_interpolation` |
| the temperature of the day, against that of 45 days later | 0.060 | 0.061 | +0.009 | 6 of 8 | fail | added later | principle `reference_forecast` |
| the number of patterns chosen on the day before each hole | 0.072 | 0.062 | -0.171 | 1 of 8 | fail | added later | strategy `eof_reconstruction` |
<!-- end table -->

<!-- table: height_helped_by_temperature_v1 holes -->
| Variant | Typical error (cm) | The rival's (cm) | Spread of the hidden height (cm) | Patterns, typically |
| --- | --- | --- | --- | --- |
| patterns shared with temperature, against the height's own | 24.6 | 24.9 | 27.2 | 2 |
| the temperature of 45 days later, which knows nothing of the day | 24.7 | 24.9 | 27.2 | 5 |
| the temperature given a third of the weight | 24.8 | 24.9 | 27.2 | 2 |
| only the two summers | 23.6 | 23.6 | 25.9 | 5 |
| against a straight line in time at each cell | 24.6 | 18.0 | 27.2 | 2 |
| holes that last sixty days, against the same line | 30.1 | 26.3 | 26.8 | 5 |
| the temperature of the day, against that of 45 days later | 24.6 | 24.7 | 27.2 | 2 |
| the number of patterns chosen on the day before each hole | 26.9 | 24.9 | 27.2 | 20 |
<!-- end table -->

- **Temperature does not help, against the prediction.** The gain is 2 %, and the temperature of 45 days later, which knows nothing of the day, gains 1.5 %. From one draw of the holes to another the gain runs from −6 % to +15 %, and that of the wrong day from −10 % to +11 %. With one draw, and without the second comparison, a gain could have looked real.
- **The two do go together**, which is why the prediction was plausible: within a season, height and temperature at one place have a correlation of 0.38. But the few patterns of a season do not carry that over into a hole.
- **A straight line in time beats the patterns again**, as in section 19: 18 cm against 25 cm, where the hidden height varies by 27 cm. It wins even across holes of sixty days, against the prediction.
- **The claim about choosing the number of patterns holds, and it caught us first.** The first run chose the number by hiding cells on the day next to each hole, as the bench does under clouds. That is a far easier test than a hole of twenty days. It typically chooses twenty patterns, where two do better, and that costs 17 % (the last row).
- **The limit was changed after the first run**, from any gain to a gain of a tenth, because the sign of the gain moves with the draw of the holes. Under the first limit the gain of 2 % would count as a pass, and so would that of the wrong day. The run also changed to every second cell, four draws in place of three, at most 30 passes in place of 50, and the better way of choosing the number of patterns. Three of the six predictions did not hold.
- **What is worth trying next:** a method that knows the order of the days and the link between the two variables at each place, such as a Gaussian process over both.

# The bench, as designed

The section of the knowledge base's design page that described the bench, unchanged.


The bench makes fake instances with known truth, so every claim in the knowledge base can be checked against a right answer.
It is the fifth component, next to the vocabulary, syntax, selection and the uses, and without it the rest is unverified.

**What it holds.**

| Part | What it is | Built so far |
| --- | --- | --- |
| Referee | for each domain, the simplest model that is still the real physics, used as truth | a Gaussian plume; a random field of known covariance |
| Generator | a way to make observations of that truth | a linear imaging spectrometer; altimeter tracks with noise and flags |
| Scenario | a sentence, a parse, a truth, observations, what the solver may see, and a tolerance | four, one per sentence |
| Variant | a scenario with one deliberate defect, naming what it tests and whether the plan should pass | twenty-two across the four |

**Every variant names what it tests, and says whether the plan should pass.**
A variant tests a concept, an axis or the sentence itself.
A variant that tests nothing is decoration and is removed.

```yaml
id: permian_point_source_v1
runner: methane
sentence: estimate_methane_flux
parse: retrieve_convert_mask_quantify
truth:
  referee: gaussian_plume
  source_rate_kg_per_s: 0.1389        # 500 kg/h
  wind_speed_m_per_s: 3.0
  air_temperature_K: 288.15
visible_to_solver: [hyperspectral_scene, unit_absorption_spectrum, wind_estimate]
expected: {relative_tolerance: 0.25}
variants:
  - {id: baseline, expect: pass, tests: sentence/estimate_methane_flux}
  - {id: wind_estimate_low_by_30pct, wind_error: -0.30, expect: fail, tests: axis/accuracy}
  - {id: air_colder_by_15K, air_temperature_K: 273.15, expect: pass, tests: concept/units_bookkeeping}
  - {id: cloud_over_one_side, hidden: one_side, expect: fail, tests: concept/sampling_adequacy}
```

A variant expected to fail is as useful as one expected to pass: the bench fails only when an outcome is *not as expected*.

**Rules for building a scenario.**

- **The referee and the plan must not share constants.** If both convert units with one number, a wrong value cancels. The referee has its own air.
- **A pass can be two errors cancelling.** A wind estimate 30 % too high passes, because the mask loses mass; the same error the other way fails. Both variants are kept, and the scenario says why the first passes.
- **One draw cannot test calibration.** The sea level scenario averages over four simulated fields.
- **A yes-or-no answer is scored as a rate.** A detection variant is many scenes that differ only in their noise, and it passes when its share of "yes" is on the right side of a limit.
- **A wrong covariance barely changes a map and ruins its error bars.** Skill and calibration are separate numbers for that reason.

**What it lets the knowledge base check.**

| Check | Status |
| --- | --- |
| Sentences: the selected plan behaves as each variant expects | done for all four, on every change |
| Accuracy: the error of a chain is measured, and the knowledge base points at the file (`exercised_in`) | done for two flux chains and two detection tests |
| Evidence: selection shows what was measured beside a plan, as a caveat with its realism | done; it ranks on declared errors (rule 3) |
| Translations: a second notation agrees with the first | done for the methane plan (NumPy against radtrax and plumax) and the sea level mapping (NumPy against kernellib and gaussx) |
| Verdicts: a strategy rejected as a wrong answer really fails | not done |
| Time and memory: measured on scenarios of growing size | not done; every such cost is illustrative |

**A ladder of realism.**
Scenarios climb from toy instances, to referee physics, to realistic simulations, to real data with some truth withheld, to real data.
Each rung adds what the one below can't break, and a measurement says which rung it was made on.
Everything so far is on the referee rung, and it is too kind in known ways: the spectrometer is linear in the column, the scenes have white noise with no clutter, and the ocean is a random field at one instant.

**For each use.**

| Use | What the bench gives it |
| --- | --- |
| Document | runnable examples for every entry |
| Learn | exercises with known answers; variants that teach the concept they probe |
| Decipher | a twin of the client's problem, to try the options on before touching their data |
| Improve | measured evidence for or against a strategy, and scenarios no strategy can solve |

GeoBench is the bench for the geoscience domain.
The bench itself is general, and another domain would bring its own referees.

## 25. A filter that learns from its own errors: four sections across the Gulf Stream

A small ship crosses the Gulf Stream every ten days and has time to read the sea level in three boxes out of twenty. A Kalman filter carries the map from one crossing to the next. Two things in it can improve with experience: how unpredictable it believes each box to be (`noise_from_misfits`), and which boxes it sends the ship to (`visits_that_shrink_the_error`).
The truth is NOAA CoastWatch's daily height map, every tenth day from March 2017 to December 2025, along four longitudes between 55 and 65° W. Two cells make a box of about 55 km. A reading is the map's value plus a made-up error of 2 cm. The rung is `real_truth`, with the reservation of section 24: the map is interpolated, so it is smoother than the sea.
Each year from 2021 to 2025 is held out in turn, and the filter learns from the years before it only. "Parts won" counts those five years. A pass needs a gain of 2 % on the squared error of the whole map, and the margin.
The limits and predictions were written before any score was seen. A variant added after the first run says so in the table.

Together the two help a lot, and apart they hardly do. The error of the map, in cm:

<!-- table: gulf_stream_visits_chosen_v1 learn_and_choose -->
| Error (cm) | On the round that spreads out | Choosing its visits |
| --- | --- | --- |
| One size of noise for every box | 17.3 | 17.2 |
| The noise of each box learned | 17.1 | 14.9 |
<!-- end table -->

A filter that believes every box is alike has no reason to prefer one, so its choices are no better than a good fixed round. A filter that knows the boxes but follows a fixed round cannot act on what it knows. Only the filter that does both sends the ship to the meandering front, where the height changes most.

### Learning the noise

The filter replays the years before and finds the noise of each box under which its own forecast errors were most probable. The rival has one size of noise for every box, fitted to the same readings. Both read the same boxes.

<!-- table: gulf_stream_noise_learned_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the noise of each box, against one size for all | 345.701 | 349.779 | +0.012 | 5 of 5 | fail | pass | the sentence |
| against how much each box's readings varied | 345.701 | 347.443 | +0.005 | 5 of 5 | fail | fail | strategy `noise_from_misfits` |
| against the noise measured on the full maps, which no filter has | 345.701 | 344.844 | -0.002 | 0 of 5 | fail | fail | principle `reference_forecast` |
| one size, chosen for the smallest error bars | 471.723 | 349.779 | -0.349 | 0 of 5 | fail | fail | principle `marking_its_own_work` |
| the model wrong: every departure kept whole | 641.704 | 644.565 | +0.004 | 4 of 5 | fail | fail | strategy `noise_from_misfits` |
| a first guess of 4 cm, the entry's own setting | 345.705 | 349.779 | +0.012 | 5 of 5 | fail | pass | strategy `noise_from_misfits` |
| learned from the last year alone | 347.265 | 349.779 | +0.007 | 5 of 5 | fail | fail | principle `sampling_adequacy` |
<!-- end table -->

<!-- table: gulf_stream_noise_learned_v1 noises -->
| Variant | Error (cm) | The rival's (cm) | Error the filter reports (cm) | Noise of a box, least to most (cm) | Off the full maps' noise by a factor | The rival's |
| --- | --- | --- | --- | --- | --- | --- |
| the noise of each box, against one size for all | 18.6 | 18.7 | 19.3 | 7 to 34 | 1.14 | 1.76 |
| against how much each box's readings varied | 18.6 | 18.6 | 19.3 | 7 to 34 | 1.14 | 1.21 |
| against the noise measured on the full maps, which no filter has | 18.6 | 18.6 | 19.3 | 7 to 34 | 1.14 | 1.00 |
| one size, chosen for the smallest error bars | 21.7 | 18.7 | 1.2 | 1 to 1 | 16.76 | 1.76 |
| the model wrong: every departure kept whole | 25.3 | 25.4 | 22.5 | 4 to 27 | 1.40 | 1.70 |
| a first guess of 4 cm, the entry's own setting | 18.6 | 18.7 | 19.2 | 6 to 34 | 1.14 | 1.76 |
| learned from the last year alone | 18.6 | 18.7 | 18.4 | 6 to 33 | 1.29 | 1.76 |
<!-- end table -->

- **The noise is learned well.** It is typically within 14 % of the noise measured on the full maps, which the filter never sees. One size for every box is off by 76 %.
- **On a fixed round the map gains 1.2 %, in every year, and that is below the limit.** We predicted a pass. It could not have been one: the noise measured on the full maps, the best there is to learn, gains 1.4 %. What a box's noise changes, on a fixed round, is mostly the error bar.
- **A simpler way does nearly as well.** The spread of each box's past readings gives a map within 0.5 %, with no search.
- **Tuned on its own error bars, the filter fools itself.** It takes the smallest noise it is offered, reports an error of 1.2 cm and makes one of 21.7 cm. This is the principle `marking_its_own_work` on real data.
- **A wrong model is not repaired.** When the filter is told that no departure ever fades, the learned noise gains nothing and the error is 25.3 cm instead of 18.6.
- **The first guess does not matter:** from 4 cm, the entry's own setting, the search finds the same noise.
- **Five of the seven predictions held.** Run by hand with other reading errors, and with another round, it gained 1.5 % and 1.8 %, and the verdicts were the same.

### Choosing where to look

Before each crossing the filter picks the three boxes whose readings would shrink its total error the most. The rival is the same filter on a fixed round. Both learned the noise of the boxes on that round, and they differ only in the year held out.

<!-- table: gulf_stream_visits_chosen_v1 network -->
| Variant | Score | Baseline | Skill | Parts won | Outcome | Predicted | Tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the noise of each box learned, against a rota | 222.553 | 345.701 | +0.356 | 5 of 5 | pass | pass | the sentence |
| one size of noise for every box, against the rota | 296.913 | 349.779 | +0.151 | 5 of 5 | pass | fail | strategy `visits_that_shrink_the_error` |
| the learned noise turned end to end along the section | 380.356 | 351.019 | -0.084 | 1 of 5 | fail | fail | strategy `visits_that_shrink_the_error` |
| the noise measured on the full maps, which no filter has | 216.321 | 344.844 | +0.373 | 5 of 5 | pass | pass | strategy `visits_that_shrink_the_error` |
| against going where the error bar is largest | 222.553 | 223.951 | +0.006 | 2 of 5 | fail | fail | strategy `visits_that_shrink_the_error` |
| against a rota over the half of the boxes with the most noise | 222.553 | 237.374 | +0.062 | 4 of 5 | pass | fail | strategy `visits_that_shrink_the_error` |
| against a rota of three boxes at a time, the best of five | 222.553 | 293.490 | +0.242 | 5 of 5 | pass | added later | strategy `visits_that_shrink_the_error` |
| one size of noise, against that rota | 296.913 | 298.170 | +0.004 | 3 of 5 | fail | added later | strategy `visits_that_shrink_the_error` |
| the learned noise against one size, both choosing their visits | 222.553 | 296.913 | +0.250 | 5 of 5 | pass | added later | strategy `noise_from_misfits` |
| against a rota of the noisy half that spreads out | 222.553 | 231.069 | +0.037 | 4 of 5 | fail | added later | strategy `visits_that_shrink_the_error` |
<!-- end table -->

<!-- table: gulf_stream_visits_chosen_v1 visits -->
| Variant | Error (cm) | The rival's (cm) | Forecast error where it looked (cm) | Over the whole section (cm) | Visits to its ten favourite boxes | Boxes never visited, of 20 |
| --- | --- | --- | --- | --- | --- | --- |
| the noise of each box learned, against a rota | 14.9 | 18.6 | 30.3 | 21.9 | 100 % | 14 |
| one size of noise for every box, against the rota | 17.2 | 18.7 | 23.8 | 22.1 | 69 % | 2 |
| the learned noise turned end to end along the section | 19.5 | 18.7 | 21.4 | 22.8 | 100 % | 14 |
| the noise measured on the full maps, which no filter has | 14.7 | 18.6 | 30.2 | 21.8 | 100 % | 14 |
| against going where the error bar is largest | 14.9 | 15.0 | 30.3 | 21.9 | 100 % | 14 |
| against a rota over the half of the boxes with the most noise | 14.9 | 15.4 | 30.3 | 21.9 | 100 % | 14 |
| against a rota of three boxes at a time, the best of five | 14.9 | 17.1 | 30.3 | 21.9 | 100 % | 14 |
| one size of noise, against that rota | 17.2 | 17.3 | 23.8 | 22.1 | 69 % | 2 |
| the learned noise against one size, both choosing their visits | 14.9 | 17.2 | 30.3 | 21.9 | 100 % | 14 |
| against a rota of the noisy half that spreads out | 14.9 | 15.2 | 30.3 | 21.9 | 100 % | 14 |
<!-- end table -->

- **Choosing takes 36 % off the squared error, but a third of that is our rival's fault.** The fixed round we wrote down steps seven boxes at a time, and three steps of seven round twenty boxes end one box further on: each crossing reads the neighbours of the boxes just read. The best of five rounds steps three boxes at a time. Against that one the gain is 24 %, a typical error of 14.9 cm instead of 17.1, in all five years.
- **With one size of noise the choice is worth nothing**, 0.4 % against the good round. We predicted this failure, and the first run seemed to contradict it, with 15 % against the poor round.
- **Most of the gain is in knowing which half of the section is restless.** A fixed round over the ten boxes with the most noise comes close: the filter's choice beats it by 6 %, or by 4 % when that round spreads out, which is inside the margin. The verdict turns on the round, so we call this a tie, as predicted.
- **Going where the error bar is largest is as good** on this record, 0.6 % apart. Run by hand with another round to learn from, the gap was 4 %.
- **Wrong knowledge does harm.** With the learned noise turned end to end, the map is 8 % worse than on the poor round.
- **It never looks at 14 of the 20 boxes in a year.** The six it keeps to are the hardest to forecast: its forecast is off by 30 cm there, and by 22 cm over the section. Judged on the boxes it visits, this filter would look worse than it is; if it chose quiet boxes it would look better. Scores have to come from boxes chosen without the filter.
- **Four of the six predictions held**, and both misses come from the poor round. Four variants were added later, two of them harder rivals.
