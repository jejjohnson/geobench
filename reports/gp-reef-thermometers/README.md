# Where to put thermometers on the Great Barrier Reef

The runs, fits and figures of tutorial 18.2 of the GP series in pyrox (`docs/gp/gp_sensors.md`): where to measure next. The field is how much warmer than normal the sea around the Great Barrier Reef is, in January, February and March. We may place a few thermometers, and have to choose the places before they measure anything.

The temperatures are the monthly means of NOAA Coral Reef Watch (CoralTemp) on cells of 0.25°: 2,061 cells of sea, of which 119 hold reefs of the marine park. The normal temperatures and the settings of the GP come from 74 months of 1986 to 2010, and the rules are judged on the 48 months of 2011 to 2026. **The thermometers are not real.** A reading is the satellite's temperature of the cell plus noise of 0.2 °C. The noise is not drawn: its part of each error is computed.

**Eight thermometers by each rule.** Each number is the root mean square error in °C.

| Rule | On the reef | Promised | In the whole sea | Promised |
|---|--:|--:|--:|--:|
| Largest doubt | 0.26 | 0.22 | 0.25 | 0.24 |
| Evenly spread | 0.23 | 0.23 | 0.23 | 0.23 |
| Mutual information with the rest | 0.23 | 0.23 | 0.23 | 0.23 |
| Smallest variance in the whole sea | 0.20 | 0.22 | 0.23 | 0.22 |
| **Smallest variance on the reef** | **0.16** | 0.18 | 0.27 | 0.28 |
| The same, only cells with reefs | 0.16 | 0.17 | 0.27 | 0.28 |
| The same, with the covariance of the 74 months instead of the GP's | 0.16 | 0.17 | 0.26 | 0.28 |
| Any cells with reefs, median of 100 sets | 0.17 | | 0.28 | |
| Any cells, median of 100 sets | 0.23 | | 0.24 | |

**With the wrong length.** The eight places are chosen for the reef with a length that is wrong, and the map is made with the right one or with the wrong one.

| Length, times the fitted one | Error, map with the right one | Error, map with the wrong one | Promised with the wrong one | 90 % ranges that hold |
|--:|--:|--:|--:|--:|
| 1/4 | 0.17 | 0.18 | 0.26 | 98 % |
| 1/2 | 0.17 | 0.17 | 0.21 | 96 % |
| 1 | 0.16 | 0.16 | 0.18 | 92 % |
| 2 | 0.16 | 0.16 | 0.15 | 87 % |
| 4 | 0.16 | 0.16 | 0.12 | 80 % |

**All 91,390 ways** to put four thermometers into 40 cells: choosing one after the other gives 98 % of the largest information, and 164 sets are better. For the doubt that is left on the reef, 12 sets are better.

What came out:

- **Saying what you want to know counts more than the rule.** Eight thermometers for the reef are as good there as thirty for the whole sea, and any eight cells with reefs beat every rule that asks about the sea.
- **The largest doubt sends the thermometers to the edges of the map.** The first three are in its corners.
- **The places hardly depend on the settings, and the error bars do.**
- **A rough kernel fits best**: a Matérn-1/2 kernel with a length of 2,463 km and a size of 0.58 °C has 490 nats more than a Matérn-3/2 kernel with a constant.

| File | What it is |
|---|---|
| `data/temperature.nc`, `data/reefs.npz` | The monthly temperatures and the corners of reefs (Natural Earth), from `fetch_data.py`, which names the sources. No login is needed |
| `fits/settings.json` | The settings of three kernels, for the whole sea and for the reef |
| `fits/sea.npz` | The cells, which of them have reefs, and how much warmer than normal each month was |
| `fits/judged.json` | The places and the errors of every rule, the sets without a rule, the wrong lengths, and all sets of four |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/sensors.mjs` | Every figure in one module: what the tutorial's page loads |
| `reef.js` | The drawing code, without the numbers |
| `reef.py` | The cells, the GP and the rules |
| `check.py` | The GP against pyrox, each rule against trying every cell, and the computed noise against drawn noise |

```bash
pixi run data-pull --recursive reports/gp-reef-thermometers
pixi run dvc repro reports/gp-reef-thermometers/dvc.yaml      # the fits and the rules (about two minutes) and every figure
```

The stages use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-reef-thermometers/html/sensors.mjs ../pyrox/docs/gp/figures/
```
