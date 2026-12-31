# Maxima in space: 76 years of maps of Iberia

The fits and figures of tutorial 2.2 of the extremes series in pyrox (`docs/xtreme/xev_space_maxima.md`): spatial and sliding blocks. We take the highest temperature of every day from 1950 to 2025 in 997 cells of Spain and Portugal (E-OBS 34.0e, 0.25°), and ask what the maximum of a block of cells says, how many independent places the block is worth, and if neighbours or sliding windows can stand in for more years.

The thermometer in Seville is that of `../xev-seville-hottest-day`, and the simulated climate that of `../xev-seville-block-maxima` (`geobench.tutorials.climate`). The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

The 100-year level in the cell of Seville:

| Data | Votes | Once in 100 years | Simulated: truth inside the 90 % range | Simulated: typical error |
|---|--:|--:|--:|--:|
| one value a year | 1 | 46.2 °C (45.5 to 47.6) | 91 % | 0.63 °C |
| 25 cells round it | 1 | 46.7 °C (46.5 to 46.9) | 34 % | 0.44 °C |
| 25 cells, worth 1.85 places | 0.07 | 46.9 °C (46.3 to 48.0) | 85 % | 0.46 °C |
| all windows of 365 days | 1 | 45.8 °C (45.8 to 45.9) | 5 % | 0.53 °C |
| all windows of 365 days | 1/365 | 46.2 °C (45.5 to 47.6) | 91 % | 0.56 °C |

The windows are tested on another simulated climate than the cells: there, one value a year has an error of 0.57 °C.

What came out:

- **The size of a block is part of the question.** Round Granada the 100-year level goes from 41.5 °C in one cell to 47.0 °C in 13 × 13 cells, because the block reaches the valley.
- **Borders matter on a map.** The 25 ways to lay a block of 5 × 5 cells over Granada give a typical year between 38.1 and 41.9 °C.
- **25 cells are worth two places**, and all of Iberia about 20. So a level that a cell passes once in 50 years was passed somewhere in 55 % of the years.
- **Neighbours help, if their votes are right**, and if they share one law. Round Seville they don't quite: their spreads go from 1.6 to 2.5 °C.
- **Sliding windows add nearly nothing when there is a season**: 27,395 windows have their maximum on 203 different days.

| File | What it does |
|---|---|
| `fetch_data.py` | Cuts Iberia out of the maps of Europe (900 MB), by hand |
| `iberia.py` | The maps, blocks, θ, and the posterior on a grid that closes in |
| `fit.py` | Blocks of all sizes and borders, θ, windows, votes. A minute |
| `judge.py` | 400 simulated records, for windows and for neighbours. Five minutes on four cores |
| `check.py` | NUTS against the grid, and θ against a law whose θ is known. By hand |
| `draw.py`, `space.js` | The six figures |

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
