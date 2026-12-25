# Reports

One folder per report: its scripts and a README that says what each file is and links to the report. The tables, the saved fits and the maps are on Azure, and git holds their DVC pointers (`<name>.dvc`).

| Folder | Report |
|---|---|
| `gp-likelihood-toys/` | GP likelihoods on 149 Spanish stations (moment form) |
| `gp-precision-toys/` | US stations and Gulf Stream temperature (precision form) |
| `gp-spectral-toys/` | Sea level, rain, storm births and the hottest sea (spectral form) |
| `gp-state-space-toys/` | Real series with gaps (state-space form) |
| `gp-fully-bayesian/` | The figures of the four GP tutorial pages, and fits that average over the kernel's settings |
| `gp-four-forms/` | The introduction to the GP tutorials: one ring of sea level in all four forms |
| `gp-three-approximations/` | The opening of Part II of the GP tutorials: one box of sea level, exactly and approximated in three ways |
| `gp-every-unknown/` | The opening of Part III of the GP tutorials: the temperature under the winter ice, with the mean, the settings, the places and the noise unknown |
| `gp-many-functions/` | The opening of Part IV of the GP tutorials: height, current and temperature in the Kuroshio, tied by a shared map, by physics and by a curve |
| `gp-linear-observations/` | Tutorial 3.2 of the GP tutorials: microwave pixels as averages, the edge of the ice as a known value and fronts as slopes, off Labrador |
| `gp-full-grid/` | Tutorial 3.3 of the GP tutorials: ten thermometers at the equator through the El Niño of 1997, solved from two small matrices |
| `gp-trend-season-space/` | Tutorial 3.4 of the GP series: 43 years of temperature in the Mediterranean as a trend, a season and the weather |
| `gp-markov-chain/` | Tutorial 4.1 of the GP series: a buoy in the tropical Atlantic that went silent, and a satellite, fused with a precision of three diagonals |
| `gp-areas/` | Tutorial 4.2 of the GP tutorials: the share of hot days in 98 named seas, half of them without a buoy, from the list of seas that touch |
| `gp-space-time/` | Tutorial 4.3 of the GP series: 60 days of sea level south of Africa, from two sparse precisions and seven satellites |
| `gp-periodic-grid/` | Tutorial 5.1 of the GP series: one gap-free satellite pass from Kamchatka to Antarctica, solved with one division per wave, and a whole summer of them against five other satellites |
| `gp-equatorial-waves/` | Tutorial 5.3 of the GP series: 38 years of clouds around the equator as travelling waves, a slow part and red noise, with one FFT |
| `gp-tide-stream/` | Tutorial 6.1 of the GP series: a Kalman filter listens to 19 deep-ocean recorders, one reading every 15 seconds, and finds the tsunami of 11 March 2011 in the tide |
| `gp-coast-state-space/` | Tutorial 6.3 of the GP series: 20 years of sea level at twelve tide gauges, with waves that travel up the coast through a Kalman filter, and a search for gauges that jumped |
| `gp-two-coasts/` | Tutorial 7.1 of the GP series: the sea on both sides of Baja California as a graph, solved from its neighbours or from its patterns, with stretches of coast hidden on 20 nights |
| `gp-matheron-rule/` | Tutorial 7.2 of the GP series: 1,000 possible sea floors of the Samoan Passage from six ship crossings, how deep their sills are, and the same in 57 other pieces of the ocean |
| `gp-prediction-caches/` | Tutorial 8.3 of the GP series: the salinity that 1,440 Argo floats sent from the deep Pacific, which of their sensors drift, and how good error bars from Lanczos steps and random probes are |
| `gp-grid-holes/` | Tutorial 8.4 of the GP series: the spring bloom of 2021 in the Bay of Biscay with two thirds of the cells under clouds, solved through a mask over the full table of days and places, and clear days hidden under the clouds of other days |
| `gp-ship-lane/` | Tutorial 8.5 of the GP series: a shipping lane in 138,770 noisy pixels of nitrogen dioxide, solved from a few hundred random rows of the covariance at a time, and raced against conjugate gradients |
| `gp-stopping-early/` | Tutorial 8.6 of the GP series: the waves of an Atlantic storm from a solver that stops early, with an error bar that counts the missing steps, against fewer readings solved to the end |
