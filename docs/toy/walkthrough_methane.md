---
title: "Walkthrough: methane, from one curve to one basin"
short_title: "Methane walkthrough"
label: "toy-methane"
date: "2026-12-22"
---

21 problems on open data, each adding one idea to the ones before it, and each with its truth, its score, its rival and its split.
It shows what happens after a [toy test](#design-toy-tests) passes: how the same questions are asked while the problem grows.

What the answer can be checked against is what runs out first: 9 steps have a measured truth, 10 a stand-in, and 2 nothing measured.
Only the emission rate has a gas meter behind it.
The dataset facts were read on each dataset's own page or paper on 21 December 2026, and no data file was opened for this list, so the columns have to be checked before use. The ratings, rivals and splits are proposals. The ratings follow the [complexity scale](#toy-complexity).
None of the steps was run on its real data.

```{mermaid}
flowchart LR
  M["methane map<br/>step 5"] --> P["plume<br/>steps 6 and 7"] --> R["rate, kg/h<br/>steps 8 to 10"] --> S["source and facility<br/>steps 11 to 14"] --> L["how often it is on<br/>steps 15 to 17"] --> T["yearly total<br/>steps 18 to 21"]
  C["detection curve<br/>step 3"] --> L
  C --> T
  W["wind<br/>step 4"] --> R
```

An error made early travels all the way down. To find which stage is to blame, one stage's output is replaced with the truth, where there is one, and we see how much the final error drops.

## The steps at a glance

| Step | Map | Rating | Truth |
| --- | --- | --- | --- |
| 1. Follow global methane | D1 C1 | 1 · 1 · 1 · 1 · 2 = 6, starter | measured |
| 2. How wrong is a reported rate? | D1 C1 | 2 · 1 · 1 · 1 · 1 = 6, starter | measured |
| 3. What does a sensor miss? | D1 C1 | 1 · 2 · 1 · 1 · 2 = 7, starter | measured |
| 4. Which wind do you use? | D2 C1 | 2 · 2 · 1 · 2 · 1 = 8, starter | measured |
| 5. Turn radiance into a methane map | D2 C2 | 2 · 3 · 1 · 2 · 3 = 11, intermediate | a stand-in |
| 6. Draw the plume | D2 C2 | 2 · 2 · 2 · 2 · 3 = 11, intermediate | a stand-in |
| 7. Plume, or something that looks like one? | D3 C2 | 3 · 2 · 2 · 3 · 3 = 13, advanced | a stand-in |
| 8. From an outline to kilograms an hour | D2 C2 | 3 · 3 · 1 · 2 · 3 = 12, advanced | measured |
| 9. A rate with an honest interval | D2 C3 | 3 · 3 · 3 · 2 · 3 = 14, advanced | measured |
| 10. Two sensors, one leak | D2 C2 | 3 · 2 · 2 · 2 · 3 = 12, advanced | a stand-in |
| 11. Which plumes are the same leak? | D1 C1 | 2 · 1 · 1 · 1 · 3 = 8, starter | a stand-in |
| 12. What kind of facility is in this picture? | D3 C2 | 2 · 1 · 2 · 3 · 2 = 10, intermediate | a stand-in |
| 13. Find every well pad | D2 C2 | 3 · 1 · 3 · 3 · 2 = 12, advanced | a stand-in |
| 14. Whose leak is it? | D2 C3 | 3 · 2 · 3 · 2 · 3 = 13, advanced | a stand-in |
| 15. Seen k times in n looks | D1 C1 | 2 · 1 · 1 · 1 · 2 = 7, starter | measured |
| 16. Correct for misses and false alarms | D2 C3 | 3 · 1 · 3 · 2 · 3 = 12, advanced | a stand-in |
| 17. Will the next look see it? | D2 C2 | 2 · 1 · 2 · 2 · 2 = 9, intermediate | measured |
| 18. A few giants, many small leaks | D1 C2 | 2 · 1 · 2 · 1 · 3 = 9, intermediate | a stand-in |
| 19. Map the basin's methane | D3 C2 | 3 · 2 · 2 · 3 · 2 = 12, advanced | measured |
| 20. From the map to a flux | D3 C3 | 3 · 4 · 4 · 4 · 4 = 19, expert | nothing measured |
| 21. One basin, one year, the whole chain | D4 C4 | 4 · 4 · 4 · 4 · 4 = 20, expert | nothing measured |

## Part I: Numbers before images

Tables and series only. By the end you have the two curves everything later leans on: what a sensor misses, and how wrong the wind is. In altimetry terms: learn the instrument's error budget before you make a map.

### 1. Follow global methane

Fit a trend and a seasonal cycle to one series, then forecast three years.

- **Estimate:** Monthly global mean CH₄, in ppb
- **Method:** Harmonic regression, then a state-space model
- **Data:** NOAA GML global CH₄ trend
- **Truth:** Measured: the years you hid
- **Score:** CRPS and 90% coverage by lead time
- **Rival:** Last year's value plus last year's growth
- **Split:** Train to 2020, forecast 2021–23; repeat from earlier start years
- **Limit:** The latest year is preliminary and gets revised, so stop before it

### 2. How wrong is a reported rate?

Put the metered rate beside the satellite's estimate and learn the error: bias, spread, and whether the stated intervals hold.

- **Estimate:** The true rate, given a reported rate
- **Method:** Regression on log rates, with a group effect per team
- **Data:** Stanford controlled releases 2022
- **Truth:** Measured: the gas meter
- **Score:** CRPS of log rate; coverage of the 90% interval
- **Rival:** Believe the report. In 2022, 55% of non-zero estimates were within ±50%
- **Split:** Leave out one satellite team at a time
- **Limit:** One desert site with bright, even ground: the easy case
- **In geobench:** card `atm.ch4.emission`

### 3. What does a sensor miss?

Detected or not, as a curve in rate and wind.

- **Estimate:** The chance that a leak of rate Q in wind U is detected
- **Method:** Logistic regression, then partial pooling across sensors
- **Data:** Stanford controlled releases 2022; HRRR
- **Truth:** Measured: releases that were on, and scored as seen or missed
- **Score:** Brier and log score; a reliability plot
- **Rival:** One fixed threshold per sensor
- **Split:** Leave out whole release days
- **Limit:** A sensor that was only shown big releases has no lower end to its curve. In 2025 EMIT saw nothing smaller than 382 kg/h
- **In geobench:** card `atm.ch4.detect`; simulated so far, `detection_curve_from_overpasses_v1`

### 4. Which wind do you use?

Correct the model wind at the leak, because the rate scales with it.

- **Estimate:** Wind speed over the minutes that made the plume
- **Method:** Linear correction by hour and speed, then a GP
- **Data:** Stanford controlled releases 2024–25; ERA5; HRRR
- **Truth:** Measured: the mast at the release site
- **Score:** CRPS and bias of wind speed, by speed class
- **Rival:** Raw ERA5 and raw HRRR at 10 m
- **Split:** Hold out whole months
- **Limit:** One mast in one desert. The correction may not travel to the Permian
- **In geobench:** card `atm.met.wind`

## Part II: One scene

From radiance to a methane map, an outline, and a yes or no. The same job as finding an eddy in one SST image: a noisy field, a fuzzy edge, and look-alikes.

### 5. Turn radiance into a methane map

Matched filter on one EMIT scene: background, target spectrum, enhancement per pixel with its error.

- **Estimate:** Methane enhancement per pixel, in ppm m
- **Method:** Matched filter; then clustered and sparse versions
- **Data:** EMIT methane (L1B, L2B V002); MethaneSET
- **Truth:** A stand-in: JPL's own map of the same scene; and plume-free scenes, where the answer should be near zero
- **Score:** Spread and false bright pixels on empty scenes; correlation with JPL's map
- **Rival:** One mean and one covariance for the whole scene
- **Split:** Tune on some regions, score on others
- **Limit:** Nobody measured the column under the pixel, and JPL's map is a matched filter too, so agreeing with it is not being right
- **In geobench:** card `atm.ch4.retrieve`; simulated so far, `permian_point_source_v1 (inside the chain)`

### 6. Draw the plume

Outline the plume, and compare your outline with two groups who outlined the same scene.

- **Estimate:** Which pixels are plume
- **Method:** Threshold and connected groups; then a small U-Net
- **Data:** MethaneSET; STARCOP
- **Truth:** A stand-in: two independent sets of human-reviewed masks
- **Score:** Overlap (IoU) with each group, next to the two groups' overlap with each other; error in total mass
- **Rival:** A 95th-percentile threshold with small groups removed
- **Split:** By location; MethaneSET publishes no split, so freeze one
- **Limit:** The two groups' own agreement is the ceiling. A higher score means you copied one of them
- **In geobench:** card `atm.ch4.grid`

### 7. Plume, or something that looks like one?

Yes or no for each scene, on a set where nearly every scene is empty.

- **Estimate:** Is there a plume in this scene
- **Method:** Band ratio, then a learned detector
- **Data:** MARS-S2L; Sentinel-2 and Landsat 8/9
- **Truth:** A stand-in: analyst-verified plumes
- **Score:** Recall at a fixed false-alarm rate, on sites never seen in training
- **Rival:** The band-ratio method (MBMP): recall 0.79, but 0.69 false alarms
- **Split:** The published one: test on 2024, 1,289 sites of which 697 are new
- **Limit:** Plumes that every method and analyst missed are not in the labels, so recall is too kind
- **In geobench:** card `atm.ch4.detect`; simulated so far, `empty_and_leaking_scenes_v1, paired_detector_comparison_v1`

## Part III: One rate

How many kilograms an hour. The only part of the path with a gas meter behind it. Like a transport estimate from a section, checked against a mooring.

### 8. From an outline to kilograms an hour

Mass in the plume, divided by how long the wind took to carry it.

- **Estimate:** The emission rate at the overpass
- **Method:** Integrated mass enhancement (IME) with an effective wind
- **Data:** Stanford controlled releases 2024–25; MARS-S2L; EMIT methane (L1B, L2B V002); Sentinel-2 and Landsat 8/9; HRRR
- **Truth:** Measured: the gas meter
- **Score:** Bias and spread of log rate; coverage; and false rates on blanks
- **Rival:** IME with ERA5 wind and a fixed effective-wind formula
- **Split:** Tune on 2021–22 scenes, score on 2025
- **Limit:** Few usable scenes per sensor, since clouds and small releases remove many. Report the count beside the score
- **In geobench:** card `atm.ch4.emission`; simulated so far, `permian_point_source_v1`

### 9. A rate with an honest interval

Fit a plume model to the image with the wind unknown, and return a distribution, not a number.

- **Estimate:** The posterior of the rate Q
- **Method:** Bayesian plume inversion (NUTS); then an amortised version
- **Data:** Stanford controlled releases 2024–25; EMIT methane (L1B, L2B V002); Sentinel-2 and Landsat 8/9; HRRR
- **Truth:** Measured: the gas meter
- **Score:** CRPS and 50/90% coverage; must beat step 8
- **Rival:** Step 8, with its error widened to step 2's spread
- **Split:** Same as step 8
- **Limit:** One image fixes only Q divided by wind speed. The wind prior from step 4 does the rest, so score with the mast wind as well as the model wind
- **In geobench:** card `atm.ch4.emission`

### 10. Two sensors, one leak

Match rates for the same source from two sensors, and separate sensor disagreement from a leak that changed.

- **Estimate:** The relative bias between two sensors
- **Method:** Errors-in-variables regression with a time-gap term
- **Data:** EMIT methane (L1B, L2B V002); Carbon Mapper portal
- **Truth:** A stand-in: the other sensor
- **Score:** Spread of log ratio against time gap; coverage of the difference
- **Rival:** Assume no bias between them
- **Split:** Leave out whole sources
- **Limit:** Two sensors can share an error, such as the same wind product. Carbon Mapper also publishes EMIT plumes, so drop those pairs
- **In geobench:** card `atm.ch4.emission`

## Part IV: Sources and facilities

Turn plumes into places, find what stands on the ground there, and link the two. It follows chapters 22 to 24 of the plumax methane tutorials. Like matching eddy sightings from different passes to one eddy, then asking which cape shed it.

### 11. Which plumes are the same leak?

Turn a list of plumes into a list of sources, by grouping origins that sit close together.

- **Estimate:** Which plumes share a source
- **Method:** Distance grouping, then density clustering (DBSCAN)
- **Data:** Permian flights 2019; US flights 2020–21; Permian and Denver well pads
- **Truth:** A stand-in: the mapped well pads: two plumes from one pad should be one source, two pads should be two
- **Score:** Agreement between groups and pads (adjusted Rand index); how the number of sources moves as the distance goes from 50 to 500 m
- **Rival:** The 150 m rule the flight team used
- **Split:** Choose the distance on one part of the basin, score on another
- **Limit:** A pad with a tank and a compressor is one place to a satellite and two repairs to an operator. Everything about persistence depends on this grouping
- **In geobench:** card `atm.ch4.attribute`

### 12. What kind of facility is in this picture?

Six kinds of facility, or none, from one aerial tile. A plain image classifier.

- **Estimate:** Which facility types are in the tile
- **Method:** A pretrained image network, fine-tuned; then Sentinel-2 alone, which works worldwide
- **Data:** METER-ML
- **Truth:** A stand-in: two experts who reviewed every test tile
- **Score:** Average precision (AUPRC) for each type, then their mean
- **Rival:** The paper's 0.56 mean: feedlots 0.92, but landfills only 0.26
- **Split:** The published one: 85,066 train, 515 validation, 1,018 test
- **Limit:** Training labels come from public maps and are noisier than the test labels. Check that nearby tiles do not sit on both sides of the split

### 13. Find every well pad

Draw a box around each pad and tank, then list the ones no map has.

- **Estimate:** Where the pads and tanks are
- **Method:** An object detector
- **Data:** Permian and Denver well pads; Sentinel-2 and Landsat 8/9; OGIM v3.1
- **Truth:** A stand-in: hand-drawn boxes
- **Score:** Precision and recall by basin; and the share of found pads missing from OGIM
- **Rival:** The paper's detector: precision 0.96, recall 0.90
- **Split:** Train on the Permian, test on Denver
- **Limit:** That score used 30–70 cm Google Earth pictures you cannot ship. On open 10 m Sentinel-2 expect less, and treat it as a new baseline

### 14. Whose leak is it?

Link each source to a facility, using distance, wind direction and facility type, with “none of these” allowed.

- **Estimate:** The facility behind the source, or none
- **Method:** A distance-and-wind score, then a probabilistic link
- **Data:** Carbon Mapper portal; Permian flights 2019; Permian and Denver well pads; OGIM v3.1; HRRR
- **Truth:** A stand-in: for a satellite plume, where an aircraft saw the same source at 3–8 m; and the sector an analyst gave it
- **Score:** Log score and top-1 accuracy. Then delete the linked facility from the map and count how often the answer becomes “none”
- **Rival:** The nearest facility in OGIM
- **Split:** Leave out whole blocks of the basin
- **Limit:** Carbon Mapper assigns sectors using facility maps too, so that label is not independent of your input. A leak from a site no map holds looks like “none”, which is where step 13 helps
- **In geobench:** card `atm.ch4.attribute`

## Part V: One source over time

How often it leaks, and whether the next look will see it. The sampling problem of a 10-day altimeter repeat over a feature that lives for two days.

### 15. Seen k times in n looks

The simplest persistence estimate, with an interval, for one source.

- **Estimate:** The chance that a clear look detects this source
- **Method:** Beta-binomial, by hand
- **Data:** Carbon Mapper portal
- **Truth:** Measured: later looks you held back
- **Score:** Log score of seen or not seen on later days
- **Rival:** The raw fraction k/n
- **Split:** By date, first looks to train
- **Limit:** A source is on the list because it was seen, so drop the look that discovered it. This is how often it is detected, not how often it leaks
- **In geobench:** card `atm.ch4.persistency`

### 16. Correct for misses and false alarms

Bring in the detection curve from step 3 and the false-alarm rate from step 7, and go from “how often seen” to “how often on”.

- **Estimate:** The fraction of time the source is emitting
- **Method:** Occupancy model with false positives, pooled across sources
- **Data:** Carbon Mapper portal; Stanford controlled releases 2022; Stanford controlled releases 2024–25
- **Truth:** A stand-in: what a second sensor, with a different detection curve, saw at the same sources
- **Score:** Log score on the second sensor's looks
- **Rival:** Step 15
- **Split:** Fit on one sensor, score on the other
- **Limit:** From counts alone, a rarely-on source and a false-alarm site look the same. Snapshots also cannot separate many short leaks from a few long ones
- **In geobench:** card `atm.ch4.persistency`; simulated so far, `annual_emissions_from_overpasses_v1`

### 17. Will the next look see it?

Rank known sources by the chance of a detection at the next clear overpass.

- **Estimate:** Detection at the next clear look
- **Method:** Poisson or renewal process with wind as an input
- **Data:** Carbon Mapper portal; ERA5
- **Truth:** Measured: the next look, when it comes
- **Score:** Brier and log score; hits in the top 10% of the list
- **Rival:** Step 15's fraction, the same for every day
- **Split:** Rolling in time
- **Limit:** Satellites that are pointed go back to where they saw something, so looks are not random
- **In geobench:** card `atm.ch4.persistency`

## Part VI: Many sources, then the basin

The size distribution, the regional column, the regional flux, and at the end the whole chain at once. From single eddies to the basin's heat budget: the small ones you never resolved still count.

### 18. A few giants, many small leaks

Fit the distribution of leak rates while allowing for the small ones nobody saw.

- **Estimate:** The distribution of leak rates in the basin
- **Method:** Lognormal and generalised Pareto, thinned by the detection curve
- **Data:** Permian flights 2019; US flights 2020–21
- **Truth:** A stand-in: the 2020–21 flights over the Permian
- **Score:** Tail-weighted CRPS; share of the total from the top 10%
- **Rival:** A lognormal fitted to the seen leaks only
- **Split:** Fit on 2019, score on 2020 and 2021
- **Limit:** Those rates are estimates too. Later flights covered a sixth of the area, so compare only where they overlap
- **In geobench:** card `atm.ch4.inventory`

### 19. Map the basin's methane

Fill between TROPOMI swaths and clouds over the Permian.

- **Estimate:** Column methane where TROPOMI had no pixel
- **Method:** Optimal interpolation, then a scalable GP
- **Data:** TROPOMI L2 CH₄; TCCON GGG2020; ERA5
- **Truth:** Measured: whole swaths you hid; TCCON for the product's bias, at sites elsewhere
- **Score:** RMSE and CRPS, by distance to the nearest pixel
- **Rival:** A 30-day mean at each cell
- **Split:** Hold out whole orbits, never random pixels
- **Limit:** Bright or dark ground can look like gas, and hidden TROPOMI pixels share that bias
- **In geobench:** card `atm.ch4.map`; simulated so far, `basin_xch4_field_v1`

### 20. From the map to a flux

Run the wind backwards: which emissions explain the column?

- **Estimate:** Emissions per grid cell, and the basin total
- **Method:** Bayesian inversion with a transport model; then an ensemble version
- **Data:** TROPOMI L2 CH₄; Gridded EPA inventory; ERA5
- **Truth:** Nothing measured: no meter exists for a basin. Check the fit on hidden orbits, and the spread across starting inventories
- **Score:** Hidden-orbit CRPS; information gained over the inventory; total under two inventories
- **Rival:** The inventory, unchanged
- **Split:** Hold out orbits; repeat with a second inventory
- **Limit:** The answer leans on where you start. For May 2018 one published tool gave 1.8 Tg/yr from one inventory and 3.9 from another
- **In geobench:** card `atm.ch4.flux`

### 21. One basin, one year, the whole chain

Radiance in; out come each source's rate, how often it is on, and the basin's yearly total, with point sources and the diffuse rest adding up.

- **Estimate:** The basin's yearly emissions, and each source's share
- **Method:** All of the above, staged; then one joint model
- **Data:** EMIT methane (L1B, L2B V002); Sentinel-2 and Landsat 8/9; Carbon Mapper portal; TROPOMI L2 CH₄; OGIM v3.1; Stanford controlled releases 2024–25; Gridded EPA inventory; HRRR
- **Truth:** Nothing measured: scored in pieces: the meter for rates, held-back looks for persistence, hidden orbits for the column
- **Score:** Each piece's score; agreement between the bottom-up and top-down totals, with both intervals
- **Rival:** Mean seen rate × 8,760 hours, summed
- **Split:** Hold back the last three months of the year, for every sensor at once
- **Limit:** Agreement of two totals is not proof, since both can miss the same thing
- **In geobench:** card `atm.ch4.inventory`; none yet: the shared basin world is still to be built

## Rules that hold for every step

- **Split by time and by place, never by image.** Two images of one site share the same ground, so a random split tests memory. Hold out whole sites, whole orbits or whole months.
- **Tune on 2022, score on 2025.** The 2025 flow data is public now, so the test is no longer blind. Freeze the method and note its commit before opening those releases, and say how many times you scored.
- **Print the count beside the score.** MARS-S2L found 5 of 13 mid-sized releases. That is 38%, but anything from 18% to 65% fits 13 tries. On its 1,813 test plumes the same kind of interval is 77% to 81%.
- **Always include empty scenes.** A detector that says yes to everything has perfect recall. The 265 blanks from 2025 and the empty MARS-S2L scenes are as useful as the plumes.
- **Score totals for a group, not one site.** In geoknowledge's sizing simulation, with about 15 looks a year, one site's yearly total is off by 155% even with perfect rates. For 200 sites it is 12%.
- **Keep two data bundles.** The release data, Permian flights, METER-ML, the well pads, OGIM and the EPA grid are CC BY and can be shipped together. STARCOP, MethaneSET, MARS-S2L and Carbon Mapper are non-commercial, so ship a script that fetches them.

## The datasets

| Dataset | What is in it | Size and period | Licence | Access | Steps |
| --- | --- | --- | --- | --- | --- |
| [NOAA GML global CH₄ trend](https://gml.noaa.gov/ccgg/trends_ch4/) | global monthly and annual mean CH₄, yearly growth, each with an uncertainty | monthly, one series; 1983 to now (last year preliminary) | no licence stated on the page; cite the DOI | text or CSV (needs a loader) | 1 |
| [Stanford controlled releases 2022](https://zenodo.org/records/10149992) | metered release rate beside each team's blind estimate. The scenes themselves are not in it; Sentinel-2 and Landsat scenes are free elsewhere. EMIT was switched off that autumn. | 82 releases, 9 satellites, 0.03 to 1.5 t/h; 10 Oct to 30 Nov 2022, Arizona | CC BY 4.0 | one 230 MB zip on Zenodo (needs a loader) | 2, 3, 16 |
| [Stanford controlled releases 2024–25](https://purl.stanford.edu/qh001qt3946) | gas flow every second; wind at several heights every 5 s; temperature, cloud, sky images. Covers EMIT, Tanager-1, EnMAP, PRISMA, Sentinel-2 and Landsat overpasses. The teams' own estimates do not seem to be in it, only in the paper's figures and supplement. | 2025 blind year: 481 releases and 265 blanks, about 10 to 1,184 kg/h; Aug 2024 to Dec 2025, mainly Arizona | CC BY 4.0 | Stanford repository (needs a loader) | 4, 8, 9, 16, 21 |
| [EMIT methane (L1B, L2B V002)](https://data.nasa.gov/dataset/emit-l2b-estimated-methane-plume-complexes-60-m-v002) | radiance; enhancement in ppm m with uncertainty; reviewed plume outlines with a rate where one could be computed | 60 m; Aug 2022 to now; gap 13 Sep 2022 to 6 Jan 2023 | NASA open data | geotoolz-products emit; open_emit_ch4_l2b, open_ch4_plume_complexes (geotoolz reads it) | 5, 8, 9, 10, 21 |
| [Carbon Mapper portal](https://carbonmapper.org/articles/product-guide) | plumes with rate and uncertainty; sources with days seen and days looked; scene outlines. The source list counts clear looks with no plume, which is what persistence needs | 3–8 m aircraft, 30–60 m satellite; to now | non-commercial, share-alike, credit required | geotoolz-products carbonmapper (geotoolz reads it) | 10, 14, 15, 16, 17, 21 |
| [Permian flights 2019](https://zenodo.org/records/5610307) | plume list and plume images | 3,025 plumes over 54,000 km²; 7.7 looks per source on average; 22 Sep to 4 Nov 2019 | CC BY 4.0 | 0.5 MB table, 196 MB images (needs a loader) | 11, 14, 18 |
| [US flights 2020–21](https://zenodo.org/records/5606120) | plume list with rates and uncertainties, plume images | seven US states; three Permian campaigns of 595, 901 and 765 plumes; 2020 to 2021 | CC BY 4.0 | 0.7 MB table, 130 MB images (needs a loader) | 11, 18 |
| [STARCOP](https://zenodo.org/records/7863343) | hyperspectral tiles with refined plume masks | AVIRIS-NG, with simulated WorldView-3 bands; fixed set | CC BY-NC 4.0 | 61 GB on Zenodo, train and test files (needs a loader) | 6 |
| [MethaneSET](https://huggingface.co/datasets/tacofoundation/methaneset) | EMIT scenes with masks from two groups (IMEO and Carbon Mapper); Sentinel-2 and Landsat sets | 721 EMIT scenes, 21 of them plume-free; fixed set | CC BY-NC-SA 4.0 | Hugging Face; the EMIT part is 1.2 TB (needs a loader) | 5, 6 |
| [MARS-S2L](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L/blob/main/README.md) | Sentinel-2 and Landsat image pairs, checked plumes, rate, wind, and why a scene was unusable. Has its own split of controlled-release scenes: keep it out of training | about 87,000 pairs of 200 × 200 pixels; 2018 to 2024 | CC BY-NC-SA 4.0 | Hugging Face, about 100 GB (needs a loader) | 7, 8 |
| [Sentinel-2 and Landsat 8/9](https://registry.opendata.aws/sentinel-2/) | multispectral scenes | 20–30 m in the methane bands, every few days; 2013 (Landsat 8), 2015 (Sentinel-2) to now | open | geocatalog STAC (geotoolz reads it) | 7, 8, 9, 13, 21 |
| [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | 10 m wind, boundary layer, pressure | 0.25°, hourly; 1940 to now | Copernicus licence | xrtoolz-products CDS (geotoolz reads it) | 4, 17, 19, 20 |
| [HRRR](https://registry.opendata.aws/noaa-hrrr-pds) | 10 m wind over the US | 3 km, hourly; 2014 to now | open, credit requested | AWS open data (needs a loader) | 3, 4, 8, 9, 14, 21 |
| [OGIM v3.1](https://zenodo.org/records/7466758/latest) | wells, tanks, compressors, plants, pipelines | about 7.6 million records, 190 countries; published 24 Nov 2026 | CC BY 4.0 | 3.8 GB GeoPackage on Zenodo (needs a loader) | 13, 14, 21 |
| [METER-ML](https://zenodo.org/records/6911013) | aerial and satellite tiles labelled with six kinds of methane facility, plus look-alikes and empty land. The six are livestock feedlots, landfills, coal mines, processing plants, refineries and terminals, and wastewater plants. Oil and gas wells are not among them. | 86,599 tiles; NAIP at 1 m, Sentinel-1 and Sentinel-2 at 10–60 m; fixed set, US | CC BY 4.0 | 111 GB on Zenodo, split published (needs a loader) | 12 |
| [Permian and Denver well pads](https://zenodo.org/records/11660152) | hand-drawn boxes on well pads and storage tanks; model detections over both whole basins, each tank tied to its pad. The pictures are Google Earth's and are not included, only the boxes and their coordinates | 12,490 pads and 10,470 tanks drawn by hand; published 2024 | CC BY 4.0 | one 49 MB zip on Zenodo (needs a loader) | 11, 13, 14 |
| [TROPOMI L2 CH₄](https://www.earthdata.nasa.gov/data/catalog/ges-disc-s5p-l2-ch4-hir-2) | column methane, raw and bias-corrected, with precision and a quality value | 5.5 × 7 km, daily swaths; 30 Apr 2018 to now | Copernicus open data | open_tropomi_ch4_l2 (geotoolz reads it) | 19, 20, 21 |
| [TCCON GGG2020](https://tccondata.org/) | ground-based column CH₄ | about 33 fixed sites; 2004 to now, by site | set per site record | netCDF (needs a loader) | 19 |
| [Gridded EPA inventory](https://zenodo.org/records/8367082) | emissions by source type | 0.1°, yearly, contiguous US; 2012 to 2018, extended to 2020 | CC BY 4.0 | open_ch4_inventory (geotoolz reads it) | 20, 21 |
