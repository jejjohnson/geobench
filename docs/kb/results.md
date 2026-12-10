# What the bench measured

Moved from the knowledge base's design pages in geostack on 8 Dec 2026.
Each section is one sentence of the knowledge base, run on its scenario in `configs/scenarios/`.

:::{note}
The tables on this page are written from the metrics files in `results/metrics/kb/` by `pixi run results-tables`, and a test fails when they are stale. The prose around them is written by hand (see [the design](#design-bench-results)).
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
