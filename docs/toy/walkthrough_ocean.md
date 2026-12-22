---
title: "Walkthrough: the ocean surface, from one mooring to a forecast"
short_title: "Ocean walkthrough"
label: "toy-ocean"
date: "2026-12-22"
---

25 problems on sea surface height, temperature, salinity and ocean colour, each adding one idea, and each with its truth, its score, its rival and its split.
Home is one box in the Gulf Stream (33–43°N, 55–65°W), where a public challenge already froze its data and its test, and some steps leave it when another place teaches more.

Truth does not run out here as it does for [methane](#toy-methane), but independence does: many ocean products have already taken in the floats or drifters we would score them on.
15 steps are checked by a different instrument, 6 on data that was hidden, 3 against a stand-in, and 1 against nothing measured.
The dataset facts were read on each dataset's own page or paper on 21 December 2026, and no data file was opened for this list, so the columns have to be checked before use. The ratings, rivals and splits are proposals. The ratings follow the [complexity scale](#toy-complexity).
None of the steps was run on its real data.

## The steps at a glance

| Step | Map | Rating | Truth |
| --- | --- | --- | --- |
| 1. Forecast the temperature at one mooring | D1 C1 | 1 · 1 · 1 · 1 · 2 = 6, starter | data you hid |
| 2. Does the satellite agree with the tide gauge? | D1 C1 | 2 · 2 · 1 · 1 · 2 = 8, starter | a different instrument |
| 3. How wrong is satellite temperature? | D1 C1 | 2 · 1 · 1 · 2 · 2 = 8, starter | a different instrument |
| 4. How wrong is satellite salinity? | D1 C1 | 2 · 2 · 1 · 2 · 2 = 9, intermediate | a different instrument |
| 5. How wrong is satellite chlorophyll? | D1 C1 | 3 · 1 · 1 · 2 · 2 = 9, intermediate | a different instrument |
| 6. Weigh the Florida Current from space | D1 C2 | 2 · 2 · 1 · 1 · 2 = 8, starter | a different instrument |
| 7. See under the clouds: temperature | D3 C2 | 3 · 1 · 2 · 3 · 2 = 11, intermediate | data you hid |
| 8. Fill between the altimeter tracks | D2 C2 | 3 · 2 · 2 · 2 · 2 = 11, intermediate | a different instrument |
| 9. Map salinity from swaths and floats | D2 C2 | 3 · 2 · 3 · 2 · 2 = 12, advanced | a different instrument |
| 10. See under the clouds: chlorophyll | D3 C2 | 3 · 2 · 2 · 3 · 3 = 13, advanced | data you hid |
| 11. Let temperature sharpen sea level | D3 C3 | 3 · 3 · 3 · 3 · 2 = 14, advanced | a different instrument |
| 12. Add SWOT to the older altimeters | D3 C3 | 4 · 3 · 3 · 4 · 3 = 17, expert | a different instrument |
| 13. Read salinity from the colour of a river plume | D2 C2 | 3 · 2 · 2 · 2 · 2 = 11, intermediate | a different instrument |
| 14. Guess the water column from its surface | D2 C3 | 3 · 3 · 3 · 3 · 2 = 14, advanced | a different instrument |
| 15. Find the chlorophyll below the surface | D2 C3 | 4 · 2 · 3 · 3 · 3 = 15, expert | a stand-in |
| 16. Call a marine heatwave | D2 C1 | 2 · 1 · 1 · 2 · 3 = 9, intermediate | a stand-in |
| 17. Find the eddies | D2 C2 | 2 · 2 · 2 · 3 · 3 = 12, advanced | a stand-in |
| 18. Will a bloom start next week? | D3 C2 | 3 · 2 · 2 · 3 · 3 = 13, advanced | data you hid |
| 19. Turn height into currents | D2 C2 | 3 · 3 · 2 · 2 · 2 = 12, advanced | a different instrument |
| 20. One column of ocean, with its physics | D1 C3 | 2 · 3 · 2 · 2 · 2 = 11, intermediate | data you hid |
| 21. Let the currents carry temperature and colour | D3 C3 | 3 · 3 · 2 · 3 · 3 = 14, advanced | data you hid |
| 22. Forecast sea level for a week | D3 C4 | 3 · 4 · 4 · 3 · 2 = 16, expert | a different instrument |
| 23. Why did the water warm? | D3 C3 | 3 · 4 · 3 · 3 · 4 = 17, expert | nothing measured |
| 24. One box, four variables, one state | D3 C4 | 4 · 4 · 4 · 3 · 3 = 18, expert | a different instrument |
| 25. The whole surface, ten days ahead, for a year | D4 C4 | 4 · 4 · 4 · 4 · 3 = 19, expert | a different instrument |

## Part I: Points and tables

One mooring, one gauge, one cable, and three tables of matchups. By the end you know how wrong each satellite is, which every later step uses as its noise level. In ML terms: estimate the observation error before you train on the observations.

### 1. Forecast the temperature at one mooring

Take the seasonal cycle out of one record in the North Pacific, then predict the next 10 days.

- **Variables:** Temperature
- **Estimate:** Daily temperature at 1 m, 1 to 10 days ahead
- **Method:** Harmonic regression, then an AR(1) with a Kalman filter
- **Data:** Ocean Station Papa mooring
- **Truth:** Data you hid: the later years of the same mooring
- **Score:** CRPS and 90% coverage by lead time
- **Rival:** Persistence, and the seasonal cycle alone
- **Split:** Train to 2016, forecast 2018 on; leave 2017 out as a buffer
- **Limit:** One quiet place. The number does not carry over to the Gulf Stream

### 2. Does the satellite agree with the tide gauge?

Remove the tide and the push of air pressure from a gauge, then see how much of the rest a passing altimeter explains.

- **Variables:** Height
- **Estimate:** Daily sea level at the gauge, tide removed, in cm
- **Method:** Harmonic tide fit, then linear regression on the nearest track
- **Data:** UHSLC tide gauges; Along-track altimetry (L3); ERA5
- **Truth:** A different instrument: the gauge
- **Score:** RMSE and explained variance, by season
- **Rival:** The gauge's own seasonal cycle
- **Split:** Hold out whole years
- **Limit:** A gauge sits in a harbour on land that may sink or rise; the track is offshore. Some of the gap is real ocean, not error

### 3. How wrong is satellite temperature?

Put the SST map beside the top reading of each Argo float and learn the bias and the spread.

- **Variables:** Temperature
- **Estimate:** Near-surface temperature, given the satellite value
- **Method:** Regression with a spread that changes with season and distance to a front
- **Data:** OSTIA SST, reprocessed (L4); Argo floats
- **Truth:** A different instrument: Argo's shallowest good reading
- **Score:** CRPS; coverage of the 90% interval
- **Rival:** Believe the map. Against Argo, 2003–2019, OSTIA differs by 0.03 K on average with a spread of 0.42 K (0.50 K in the North Atlantic)
- **Split:** Leave out whole floats, not profiles
- **Limit:** Do not use drifters here: OSTIA has already taken them in, so they would agree too well

### 4. How wrong is satellite salinity?

The same exercise for salinity, where rain, coast and cold water all make the satellite worse.

- **Variables:** Salinity
- **Estimate:** Near-surface salinity, given the satellite value
- **Method:** Robust regression on SST, wind, rain and distance to coast
- **Data:** ESA CCI salinity v5.5; Argo floats; Ship salinity from French research vessels
- **Truth:** A different instrument: Argo in the open ocean, ship salinity near the coast
- **Score:** Robust spread and CRPS, by regime
- **Rival:** Believe the product. An earlier version (v3.2) had a robust spread of 0.16 against Argo, 0.13 in good conditions, about 0.24 near coasts
- **Split:** Leave out whole floats and whole cruises
- **Limit:** The satellite feels the top centimetre and Argo starts metres down. After rain, both can be right and still differ by 0.1. The product's long-term mean already leans on Argo, so score the week-to-week changes

### 5. How wrong is satellite chlorophyll?

Match water samples to clear pixels and learn the error, in logs because it multiplies.

- **Variables:** Colour
- **Estimate:** Log₁₀ of chlorophyll, given the satellite value
- **Method:** Regression on log₁₀ chlorophyll, with a group effect per data source
- **Data:** GlobColour ocean colour; Bio-optical water samples (Valente et al.)
- **Truth:** A different instrument: chlorophyll measured in the water
- **Score:** Bias and spread in log₁₀; coverage
- **Rival:** Believe the product
- **Split:** Leave out whole cruises or sources
- **Limit:** 27 sources used different protocols, two lab methods are mixed, and some of these samples may have been used to tune the satellite algorithm. Few matchups survive clouds, so print the count

### 6. Weigh the Florida Current from space

The sea stands higher on the Bahamas side than on the Florida side. Turn that tilt into millions of cubic metres of water a second.

- **Variables:** Height
- **Estimate:** Daily transport at 27°N, in Sv
- **Method:** Linear regression on the height difference, then a model that also uses the season and past days
- **Data:** Florida Current transport at 27°N; Along-track altimetry (L3)
- **Truth:** A different instrument: the voltage on a seabed cable, itself checked by ship sections
- **Score:** RMSE in Sv; coverage
- **Rival:** NOAA's own altimeter estimate, about 2.1 Sv; and the long-term mean of about 32 Sv
- **Split:** Fit on one decade, score on another
- **Limit:** NOAA fitted its line to this same cable, so refit it on your training years before you compare. Drop the days filled by pressure gauges

## Part II: One variable, one map

The same job four times: fill the holes. The holes differ. Clouds for temperature and colour, empty space between tracks for height, blur for salinity. In ML terms: one regression problem with four masks and four noise models.

### 7. See under the clouds: temperature

Hide clear pixels under cloud shapes borrowed from other days, then fill them.

- **Variables:** Temperature
- **Estimate:** SST where there was no clear pixel
- **Method:** Optimal interpolation, then empirical modes (DINEOF), then a GP
- **Data:** SST with its cloud gaps (L3S); Argo floats
- **Truth:** Data you hid: the clear pixels you hid; Argo as a second check
- **Score:** RMSE and CRPS by distance to the nearest clear pixel; and the sharpness of fronts
- **Rival:** The last clear value at each pixel
- **Split:** Hold out whole days; borrow real cloud masks
- **Limit:** Hidden pixels were clear, and water under real cloud may differ. Only Argo sees that
- **In geobench:** card `ocn.sst.map`; simulated so far, `sst_cloud_gaps_v1`

### 8. Fill between the altimeter tracks

Map a 10° box of the Gulf Stream for 2017 from five altimeters, and face a sixth that no method saw.

- **Variables:** Height
- **Estimate:** Daily sea level on a grid
- **Method:** Optimal interpolation, then a scalable GP
- **Data:** SSH challenge 2021a
- **Truth:** A different instrument: CryoSat-2, set aside by the challenge
- **Score:** The challenge's RMSE score, and the shortest wavelength resolved
- **Rival:** The challenge's own interpolation: 0.85 and 140 km. DUACS: 0.88 and 152 km
- **Split:** The published one. Never open CryoSat-2 while tuning
- **Limit:** The scores of good methods sit between 0.88 and 0.90, so read the wavelength, not the score
- **In geobench:** card `ocn.ssh.map`; simulated so far, `gulf_stream_like_field_v1`

### 9. Map salinity from swaths and floats

The satellite sees everywhere but blurs and drifts; floats are exact but far apart. Combine them, each with its own error.

- **Variables:** Salinity
- **Estimate:** Weekly surface salinity on a 0.25° grid
- **Method:** A GP with one bias field per satellite pass
- **Data:** SMOS salinity swaths (L3); Argo floats; Ship salinity from French research vessels
- **Truth:** A different instrument: Argo floats left out whole, and ship tracks
- **Score:** RMSE and CRPS, near fronts and away from them
- **Rival:** Floats alone; satellite alone
- **Split:** Leave out whole floats, by region
- **Limit:** Do not start from the multi-observation product in Copernicus Marine: it has already taken in the floats you want to score on
- **In geobench:** card `ocn.sss.map`

### 10. See under the clouds: chlorophyll

The step 7 problem on a field that changes a hundredfold and is patchier than temperature.

- **Variables:** Colour
- **Estimate:** Log₁₀ chlorophyll where there was no clear pixel
- **Method:** DINEOF on logs, then a GP or a small network
- **Data:** GlobColour ocean colour
- **Truth:** Data you hid: the clear pixels you hid
- **Score:** RMSE in log₁₀, and how much fine structure survives
- **Rival:** The 8-day average at each pixel; then the filled L4 product
- **Split:** Hold out whole days under borrowed cloud masks
- **Limit:** The filled product has seen your hidden pixels, so it is a comparison, not a fair rival
- **In geobench:** card `ocn.oc.map`

## Part III: One variable helps another

Temperature sharpens height, colour stands in for salinity, and the surface hints at what lies below it. In ML terms: does the extra input channel earn its place? Always run the step with it and without it.

### 11. Let temperature sharpen sea level

Fronts in SST and slopes in height often line up. Does adding SST resolve smaller eddies?

- **Variables:** Height, temperature
- **Estimate:** Daily sea level on a grid
- **Method:** A two-input network, then a variational one (4DVarNet)
- **Data:** SSH challenge 2021a; OSTIA SST, reprocessed (L4)
- **Truth:** A different instrument: CryoSat-2 again
- **Score:** Resolved wavelength, with SST and without it
- **Rival:** Your own step 8. On the leaderboard one network goes from 113 km to 100 km when SST is added
- **Split:** Same as step 8
- **Limit:** In summer the sun warms a thin skin that hides the front, so report the gain by season
- **In geobench:** card `ocn.ssh.map`

### 12. Add SWOT to the older altimeters

A swath 2 km fine but seen again only after 21 days, joined to thin lines seen more often.

- **Variables:** Height
- **Estimate:** Daily sea level at finer scale
- **Method:** Multiscale interpolation with an error model for the swath
- **Data:** SWOT KaRIn L3, version 3.0; Along-track altimetry (L3); SSH challenge 2024 with SWOT; Global Drifter Program, hourly
- **Truth:** A different instrument: SARAL/AltiKa and drifters, set aside by the challenge
- **Score:** Resolved wavelength; error with and without SWOT
- **Rival:** The same method with the nadir altimeters only
- **Split:** The published one, Aug 2023 to May 2024
- **Limit:** SARAL is a line about 7 km per point, so it cannot confirm the finest detail that SWOT adds. The challenge is still being built
- **In geobench:** card `ocn.ssh.map`

### 13. Read salinity from the colour of a river plume

Amazon water is fresh and brown. Use its colour, at 4 km, to draw the plume that a 50 km salinity pixel blurs.

- **Variables:** Salinity, colour
- **Estimate:** Salinity across the plume
- **Method:** Linear mixing line, then one whose slope varies in space
- **Data:** GlobColour ocean colour; ESA CCI salinity v5.5; Ship salinity from French research vessels
- **Truth:** A different instrument: ship salinity
- **Score:** RMSE below 30, from 30 to 35.5, and at the plume edge
- **Rival:** Fournier et al. (2015): RMSE 2.1, bias 1.2; and the satellite salinity itself
- **Split:** Leave out whole cruises; train on one season, test on another
- **Limit:** Past about 35.5 colour stops following salinity, and plankton can change the colour with no change in salt
- **In geobench:** card `ocn.sss.map`

### 14. Guess the water column from its surface

Height feels the whole column. With temperature, can it tell you the profile below? And does salinity add anything?

- **Variables:** Height, temperature, salinity
- **Estimate:** Temperature and salinity from the surface to 1,000 m
- **Method:** Regression on empirical modes, then an ensemble of networks
- **Data:** Argo floats; DUACS maps (L4); OSTIA SST, reprocessed (L4); ESA CCI salinity v5.5
- **Truth:** A different instrument: Argo floats left out whole
- **Score:** RMSE by depth; error in mixed-layer depth; share of profiles that are unstable
- **Rival:** The monthly climatology. OSnet, made for the Gulf Stream, reaches 40 m on mixed-layer depth
- **Split:** Leave out whole floats. OSnet held out a random 20% of profiles, which is easier
- **Limit:** GLORYS12 reaches 38.6 m, but it has already seen these floats

### 15. Find the chlorophyll below the surface

Satellites see the top; the richest layer is often deeper. Predict the profile from colour, height and the float's own temperature.

- **Variables:** Colour, height
- **Estimate:** Chlorophyll at each depth
- **Method:** A small ensemble of networks, as in SOCA
- **Data:** BGC-Argo chlorophyll; GlobColour ocean colour; DUACS maps (L4); Argo floats
- **Truth:** A stand-in: fluorescence on BGC-Argo floats: light given off by plankton, not chlorophyll itself
- **Score:** Error by depth in log₁₀; depth of the maximum; CRPS
- **Rival:** The mean profile for that surface value. SOCA reports r² 0.87 and 0.19 mg/m³
- **Split:** One whole float held out at a time
- **Limit:** The sensors read about twice too high before correction, and part of the correction can come from satellite colour. SOCA kept only six floats fully apart, so compare on whole floats
- **In geobench:** card `ocn.oc.derive`

## Part IV: Events in the map

Yes-or-no questions: a heatwave, an eddy, a bloom. In ML terms: segmentation and classification where the labels come from another algorithm.

### 16. Call a marine heatwave

Mark each day as heatwave or not: warmer than the 90th percentile for that date, five days or more.

- **Variables:** Temperature
- **Estimate:** Heatwave or not, per day and place
- **Method:** Day-of-year percentiles; then a chance of heatwave that carries the map's error
- **Data:** NOAA OISST v2.1; OSTIA SST, reprocessed (L4); Ocean Station Papa mooring
- **Truth:** A stand-in: the same rule on a second SST product, and on the Papa mooring
- **Score:** Hits and false alarms; error in start date; Brier score
- **Rival:** One fixed threshold per season
- **Split:** Build the climatology on 1991–2020, score later years
- **Limit:** With a fixed climatology a warming ocean ends up always in heatwave. Say which climatology you used, beside every count
- **In geobench:** card `ocn.sst.derive`

### 17. Find the eddies

Outline closed swirls in a height map, and compare with an atlas and with drifters caught going round.

- **Variables:** Height
- **Estimate:** Which pixels are inside an eddy, and which way it turns
- **Method:** Closed contours, then a segmentation network
- **Data:** DUACS maps (L4); META3.2 eddy atlas; Global Drifter Program, hourly
- **Truth:** A stand-in: the META3.2 atlas; looping drifters as the independent check
- **Score:** Overlap with the atlas; share of looping drifters that fall inside an eddy turning the right way
- **Rival:** A threshold on the Okubo–Weiss parameter
- **Split:** By year and by region
- **Limit:** The atlas is an algorithm run on this same map. Matching it means you copied it; only the drifters are news
- **In geobench:** card `ocn.ssh.derive`

### 18. Will a bloom start next week?

From this week's colour, temperature, eddies and heat flux, give the chance that chlorophyll crosses a bloom threshold.

- **Variables:** Colour, temperature, height
- **Estimate:** The chance of a bloom in the next 8 days
- **Method:** Logistic regression, then boosted trees
- **Data:** GlobColour ocean colour; OSTIA SST, reprocessed (L4); DUACS maps (L4); ERA5
- **Truth:** Data you hid: next week's clear pixels
- **Score:** Brier and log score; hits in the top 10% of the list
- **Rival:** How often that week blooms at that place
- **Split:** Hold out whole years; keep blocks of ocean apart
- **Limit:** “bloom” is a threshold you chose, and cloudy weeks have no label. Report how many cells were scored
- **In geobench:** card `ocn.oc.derive`

## Part V: Put the ocean's physics in

Balance, mixing, stirring, then vortex dynamics. Quasi-geostrophy (QG) arrives at step 22, after three simpler models have been scored. In ML terms: a stronger prior, and each step tests whether it beats a method that has none.

### 19. Turn height into currents

Balance the slope against the Earth's rotation, add what the wind drags along, and check it with drifters.

- **Variables:** Height
- **Estimate:** The current at 15 m, east and north
- **Method:** Geostrophy, then plus an Ekman term, then a GP on what is left
- **Data:** DUACS maps (L4); Global Drifter Program, hourly; ERA5
- **Truth:** A different instrument: drifters that still have their drogue
- **Score:** Error vector in m/s; share with the right direction
- **Rival:** Geostrophy alone. The Copernicus total-current product is within 0.12 m/s at 15 m
- **Split:** Leave out whole drifters, and years
- **Limit:** The mean height map under the anomalies was itself made with drifters, so the mean flow is not fully independent. Geostrophy fails near the equator
- **In geobench:** card `ocn.ssh.derive`; simulated so far, `geostrophic_currents_from_a_map_v1`

### 20. One column of ocean, with its physics

Heat, wind and rain go in at the top. Can a one-dimensional mixing model beat step 1 at the same mooring?

- **Variables:** Temperature, salinity
- **Estimate:** Temperature, salinity and mixed-layer depth, 1 to 10 days ahead
- **Method:** A bulk mixed-layer model with fitted parameters, then the same with an ensemble Kalman filter
- **Data:** Ocean Station Papa mooring; ERA5
- **Truth:** Data you hid: the later years of the mooring
- **Score:** CRPS by lead time, for each quantity
- **Rival:** Step 1. If the physics does not beat an AR(1), say so
- **Split:** Same as step 1; give it forecast-like fluxes as well as measured ones
- **Limit:** Measured fluxes are not known ahead of time, so with them this is a hindcast. Water also arrives sideways, and one column cannot see that

### 21. Let the currents carry temperature and colour

Move today's SST and chlorophyll along step 19's currents for three days. Do the filaments end up in the right place?

- **Variables:** Height, temperature, colour
- **Estimate:** SST and log₁₀ chlorophyll, 1 to 3 days ahead
- **Method:** Semi-Lagrangian advection, then plus a learned source term
- **Data:** DUACS maps (L4); SST with its cloud gaps (L3S); GlobColour ocean colour
- **Truth:** Data you hid: the next clear pixels
- **Score:** RMSE, and how far fronts are misplaced in km
- **Rival:** Persistence; and the same model with the currents set to zero
- **Split:** Hold out whole months; report by season
- **Limit:** Plankton grow and water exchanges heat with the air, so an error can come from the source term, not from the current

### 22. Forecast sea level for a week

Step a map forward with quasi-geostrophic dynamics, then with a learned model, and score on tracks that have not been flown yet.

- **Variables:** Height
- **Estimate:** Sea level 1 to 7 days ahead
- **Method:** One-layer QG, then an emulator or a neural forecaster
- **Data:** DUACS maps (L4); Along-track altimetry (L3); Global Drifter Program, hourly
- **Truth:** A different instrument: a withheld altimeter after the start date, and drifters
- **Score:** RMSE and resolved wavelength by lead time
- **Rival:** Today's map, unchanged. In one 2023 test, day-7 current direction was right 62% of the time with a held DUACS map and 70% with a learned forecast (ORCAst)
- **Split:** Train before 2023, score after
- **Limit:** Delayed maps use passes from after the date they show. Start from data that existed that day, or the forecast has seen the future
- **In geobench:** card `ocn.ssh.forecast`; simulated so far, `sla_forecast_v1`

### 23. Why did the water warm?

Split one heatwave into heat from the air, warm water carried in, and mixing from below. Start with the 2015–16 event off the north-eastern US.

- **Variables:** Temperature, height
- **Estimate:** Each term's share of the warming
- **Method:** A mixed-layer heat budget with an error on every term
- **Data:** OSTIA SST, reprocessed (L4); DUACS maps (L4); ERA5; Argo floats
- **Truth:** Nothing measured: nobody measures the shares. Check that the budget closes, and that the answer holds with a second flux product
- **Score:** Size of the leftover against the warming; spread of the shares across inputs
- **Rival:** All of it from the air
- **Split:** Set the method on other events, then run this one once
- **Limit:** A budget can close with two wrong terms that cancel. One paper on this event points to the jet stream first, then to Gulf Stream rings, without giving shares

## Part VI: All four together

One state that holds height, temperature, salinity and colour, first as a map, then as a forecast. In ML terms: a multi-task model that has to beat your own best single-task ones.

### 24. One box, four variables, one state

Estimate height, temperature, salinity and colour together in the step 8 box, so that a front is one front in all four.

- **Variables:** Height, temperature, salinity, colour
- **Estimate:** The daily surface state, with its uncertainty
- **Method:** An ensemble filter with QG and carried tracers; then a joint neural version
- **Data:** SSH challenge 2021a; SST with its cloud gaps (L3S); SMOS salinity swaths (L3); GlobColour ocean colour; Argo floats; Global Drifter Program, hourly
- **Truth:** A different instrument: CryoSat-2 for height, floats left out for temperature and salinity, drifters for current. Colour has only hidden pixels
- **Score:** CRPS per variable; coverage; distance between the same front in two variables
- **Rival:** Your best single-variable maps, from steps 7 to 11
- **Split:** One set of withheld sources, frozen before any run, for all four variables
- **Limit:** A gain in one variable can hide a loss in another, so never publish only the average

### 25. The whole surface, ten days ahead, for a year

Every week, start from what was known that day and forecast all four variables for 10 days: first the box, then a second region it was not tuned on.

- **Variables:** Height, temperature, salinity, colour
- **Estimate:** SSH, SST, SSS and chlorophyll, 1 to 10 days ahead
- **Method:** Everything above, cycled; then an emulator
- **Data:** Along-track altimetry (L3); SWOT KaRIn L3, version 3.0; SST with its cloud gaps (L3S); SMOS salinity swaths (L3); GlobColour ocean colour; Argo floats; Global Drifter Program, hourly; ERA5; GLORYS12 reanalysis; OceanBench (Mercator)
- **Truth:** A different instrument: tracks, floats and drifters that arrive later; for colour, later clear pixels
- **Score:** CRPS and resolved scale by lead time and variable; days of skill over persistence
- **Rival:** Persistence, step 22, and the forecasts already in OceanBench: GLO12, GLONET, XiHe and WenHai
- **Split:** Tune up to 2023, score on 2024, as OceanBench does
- **Limit:** OceanBench has no colour, so that part has no rival yet. Fields between the measurements stay unchecked, so call this skill where we looked

## Has the product already seen the truth?

A float that helped make a map will always agree with it: this is the ocean's version of test data leaking into training.

| Product | Already inside it | Still fair to score on |
| --- | --- | --- |
| DUACS height maps | every altimeter flying at the time | drifters; or remake the map without one satellite, as the challenges do |
| OSTIA temperature | satellites, drifters and moored buoys | Argo |
| CCI salinity | satellites; its long-term mean is adjusted with Argo-based maps | ship salinity; Argo for week-to-week changes |
| Multi-observation salinity (Copernicus) | satellites and in-situ profiles, Argo among them | ship tracks that it did not use |
| META3.2 eddies | the DUACS maps | looping drifters |
| GLORYS12 reanalysis | altimetry, satellite temperature and Argo | drifters; ship salinity |
| Mean height map (MDT) | drifters and floats, for the mean flow | changes about the mean, not the mean itself |
| SOCA chlorophyll profiles | BGC-Argo, Argo and altimetry | whole BGC-Argo floats it never used; water samples |

## Rules that hold for every step

- **Hold out floats and drifters whole.** A float surfaces every ten days in nearly the same water. Split its profiles at random and the test sits next to the training set.
- **Report the scale, not only the error.** A smooth map wins on RMSE because it never puts an eddy in the wrong place. In the 2021a challenge the scores span 0.85 to 0.90, while the resolved wavelength runs from 152 km down to 100.
- **Split the score by regime.** Coast, energetic open ocean and quiet open ocean behave like three datasets. One average is mostly the quiet one.
- **Score chlorophyll in logs.** It spans orders of magnitude and its errors multiply. In plain units a few coastal pixels decide everything.
- **Match the depth and the footprint.** A satellite sees a thin skin over many kilometres; a float reads one point metres down. Part of the gap is the ocean, so give the comparison its own error term.
- **Run it as if it were that day.** Delayed products use later passes and later corrections. For steps 18, 21, 22 and 25, start from what had arrived by then.

## The datasets

| Dataset | What is in it | Size and period | Licence | Access | Steps |
| --- | --- | --- | --- | --- | --- |
| [Ocean Station Papa mooring](https://data.pmel.noaa.gov/generic/erddap/info/papa_hourly_temp/index.htmlTable) | temperature and salinity from 1 to 300 m, currents, wind and surface weather | hourly, one point at 50.1°N 144.9°W; June 2007 on; the temperature file checked ends May 2022 | free, cite it; ask the PI before commercial use | NOAA PMEL ERDDAP (needs a loader) | 1, 16, 20 |
| [UHSLC tide gauges](https://uhslc.soest.hawaii.edu/datainfo/) | sea level, tide included | hourly and daily, by station; by station; the research-quality set runs 1–2 years behind | no licence stated; cite Caldwell et al. (2015) | ERDDAP, OPeNDAP (needs a loader) | 2 |
| [Florida Current transport at 27°N](https://www.aoml.noaa.gov/phod/floridacurrent/data_access.php) | daily volume transport from a seabed cable; ship sections; a separate altimeter estimate. On days the cable was out, pressure gauges fill in, and a flag says so | daily, one number; altimeter estimate every 10 days; 1982 to now, with gaps; altimeter estimate from 1993 | free, acknowledge NOAA | yearly text files, NOAA AOML (needs a loader) | 6 |
| [Along-track altimetry (L3)](https://data.marine.copernicus.eu/product/SEALEVEL_GLO_PHY_L3_NRT_008_044/description) | sea level anomaly under each satellite | one point about every 7 km; 1993 to now, by mission | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 2, 6, 12, 22, 25 |
| [DUACS maps (L4)](https://data.marine.copernicus.eu/) | sea level, geostrophic currents. Already an interpolated map made from every satellite: a baseline, never the truth | daily, 0.25° in the preset we have; 1993 to now | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 14, 15, 17, 18, 19, 21, 22, 23 |
| [SSH challenge 2021a](https://github.com/ocean-data-challenges/2021a_SSH_mapping_OSE) | six real altimeters, one of them set aside; the published maps to compare with; scoring notebooks | Gulf Stream, 10° × 10°; scored on 2017 | none stated; free AVISO account | AVISO+, code on GitHub (needs a loader) | 8, 11, 24 |
| [SSH challenge 2024 with SWOT](https://github.com/ocean-data-challenges/2024_DC_SSH_mapping_SWOT_OSE) | nadir altimeters and SWOT, with SARAL/AltiKa and drifters set aside | global and regional; Aug 2023 to May 2024 | parts from Copernicus Marine and AVISO | GitHub; its authors still mark it as under construction (needs a loader) | 12 |
| [SWOT KaRIn L3, version 3.0](https://www.aviso.altimetry.fr/en/data/products/sea-surface-height-products/global/swot-l3-ocean-products.html) | sea level anomaly in a wide swath, currents, quality flag | 2 km grid; 250 m version; 2023 to now | AVISO+ licence, free account | AVISO FTP or THREDDS (needs a loader) | 12, 25 |
| [SST with its cloud gaps (L3S)](https://data.marine.copernicus.eu/) | SST from infrared and microwave sensors | daily, about 0.02 to 0.25°; varies by product | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 7, 21, 24, 25 |
| [OSTIA SST, reprocessed (L4)](https://catalogue.marine.copernicus.eu/documents/QUID/CMEMS-SST-QUID-010-011.pdf) | gap-free SST with an error estimate. Drifters are already inside it, Argo is not | 0.05°, daily; Oct 1981 to within a year of now | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 3, 11, 14, 16, 18, 23 |
| [NOAA OISST v2.1](https://www.ncei.noaa.gov/products/optimum-interpolation-sst) | gap-free SST | 0.25°, daily; 1981 to now | NOAA open data | NCEI (needs a loader) | 16 |
| [ESA CCI salinity v5.5](https://catalogue.ceda.ac.uk/uuid/7294d93479654c139770f13fae4142d1/) | salinity from SMOS, Aquarius and SMAP, with an error | about 50 km, on a 0.25° grid; weekly and monthly; 2010 to 2023 | not stated on the record page | CEDA archive (needs a loader) | 4, 13, 14 |
| [SMOS salinity swaths (L3)](https://data.marine.copernicus.eu/) | salinity by ascending and descending pass | about 0.25°, daily; 2010 to now | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 9, 24, 25 |
| [Ship salinity from French research vessels](https://seanoe.org/data/00284/39475) | salinity measured under way, a few metres down | along ship tracks, global; 2001 to 2024 | CC BY 4.0 | one 289 MB file on SEANOE (needs a loader) | 4, 9, 13 |
| [Argo floats](https://seanoe.org/data/00311/42182) | temperature and salinity profiles to 2,000 m | about 100,000 profiles a year; about 2000 to now | CC BY 4.0 | xrtoolz-products CMEMS (CORA); 91 GB snapshot on SEANOE (geotoolz reads it) | 3, 4, 7, 9, 14, 15, 23, 24, 25 |
| [GlobColour ocean colour](https://data.marine.copernicus.eu/product/OCEANCOLOUR_GLO_BGC_L3_MY_009_103/description) | chlorophyll, reflectance, dissolved-matter absorption, plankton groups | 4 km, daily, with cloud gaps (L3) or filled (L4); Sept 1997 to now | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 5, 10, 13, 15, 18, 21, 24, 25 |
| [Bio-optical water samples (Valente et al.)](https://doi.pangaea.de/10.1594/PANGAEA.941318) | chlorophyll measured in water, by two lab methods, and reflectance | points, 27 sources merged; 1997 to 2021 | CC BY 4.0 | PANGAEA (needs a loader) | 5 |
| [BGC-Argo chlorophyll](https://www.seanoe.org/data/00911/102324) | chlorophyll profiles from fluorescence, reprocessed the same way for every float. Some floats get their light level from satellite colour, so check that flag | profiles, global; version of February 2025 | CC BY 4.0 | 2 GB on SEANOE (needs a loader) | 15 |
| [Global Drifter Program, hourly](https://registry.opendata.aws/noaa-oar-hourly-gdp/) | position, current at 15 m, temperature, and whether the drogue is still attached | hourly along each path; from Oct 1987 | NOAA open data | AWS or ERDDAP (needs a loader) | 12, 17, 19, 22, 24, 25 |
| [META3.2 eddy atlas](https://www.aviso.altimetry.fr/en/data/products/value-added-products/global-mesoscale-eddy-trajectory-product/meta3-2-dt.html) | eddy outlines, size, height, path. Found by an algorithm on the DUACS maps | daily, global; 1993 to Feb 2022 | free for any purpose, AVISO account | FTP or THREDDS (needs a loader) | 17 |
| [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | wind, air pressure, surface heat fluxes, rain | 0.25°, hourly; 1940 to now | Copernicus licence | xrtoolz-products CDS (geotoolz reads it) | 2, 18, 19, 20, 23, 25 |
| [GLORYS12 reanalysis](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030) | temperature, salinity, currents, sea level, mixed layer. A model that has already seen altimetry, SST and Argo | 1/12°, daily, 50 levels; 1993 to now | free; may be passed on and adapted with credit | xrtoolz-products CMEMS (geotoolz reads it) | 25 |
| [OceanBench (Mercator)](https://github.com/mercator-ocean/oceanbench) | 10-day forecasts from GLO12 and neural systems, with scoring code against Argo, drifters and altimeter tracks. No ocean colour in it | global; forecasts for 2024 | code under EUPL 1.2 | Python package (needs a loader) | 25 |
