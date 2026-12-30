# A threshold that moves: the hot summer days of Iberia

The fits and figures of tutorial 3.4 of the extremes series in pyrox (`docs/xtreme/xev_quantile_regression.md`): a line that 95 % of the days stay below, from a quantile regression, for the summers of Seville from 1950 to 2025 (E-OBS, the maps of `../xev-iberia-space-maxima`; pull its data first).

| The line knows | In 1950 | In 2025 | Days above in a summer, 1950s | 2020s | 100-year level of 2025 |
|---|--:|--:|--:|--:|--:|
| nothing | 40.5 °C | 40.5 °C | 2.2 | 13.3 | 46.0 °C |
| the year | 39.3 °C | 41.6 °C | 5.9 | 8.5 | 47.2 °C |
| the warmth of the peninsula | 39.7 °C | 42.1 °C | 4.2 | 6.7 | 47.9 °C |

One in twenty would be 4.6 days. On 400 simulated records that warm by 0.3 °C in ten years, where today's 100-year level is 46.5 °C:

| The line knows | Mean estimate | Typical error | Truth inside the 90 % range |
|---|--:|--:|--:|
| nothing | 45.9 °C | 0.75 °C | 90 % |
| the year | 46.6 °C | 0.55 °C | 82 % |
| the year, and the range knows that the line is a guess | 46.6 °C | 0.55 °C | 92 % |

What came out:

- **The line rises by 0.31 °C in ten years** (0.20 to 0.43) in the cell of Seville. In all of Iberia it's 0.46 °C (0.39 to 0.55), and the middle of the days rises by 0.40 °C.
- **Draw whole summers again, not days**: a 90 % range of the slope from single days holds the truth in 58 % of the records, one from summers in 88 %.
- **A straight line isn't how it warmed.** The line that knows the warmth has the least loss.
- The ranges for Iberia come from every tenth cell. The mean over these is 0.47 and 0.41 °C.
- In the simulated climate that warms since 1975, the line that knows the warmth gets the true one. In the record it's a mean over 15 years, and over 8 at the ends.
- E-OBS isn't corrected for stations that moved, so single cells of the map can be wrong.

| File | What it does |
|---|---|
| `line.py` | The maps, the moving line, the events above it and the level of 100 years |
| `fit.py` | Seville's lines, their ranges, the whole year, and the slope in every cell. A minute |
| `made.py`, `judge.py` | Summers whose warming is known. Half a minute on four cores |
| `check.py` | The line against the library's, and the grid against NUTS. By hand |
| `draw.py`, `moving.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-iberia-moving-line/html/quantile_regression.mjs ../pyrox/docs/xtreme/figures/
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
