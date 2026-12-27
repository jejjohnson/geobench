# Temperature, salinity and nitrate in one kernel

The figures and numbers of tutorial 5.6 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-share/): when does it help to guess several outputs together? The bottles are those of [`kern-water-bottles/`](../kern-water-bottles/). The settings of the shared kernel come from the cruise of autumn 2015, and the test is autumn 2012: 15 of 75 stations hidden, ten draws, 1,207 bottles.

| Error of the nitrate, µmol/kg; known at … stations | 3 | 6 | 12 | 24 | 60 |
|:--|--:|--:|--:|--:|--:|
| Nitrate alone, with its own kernel | 6.02 | 4.62 | 3.70 | 4.05 | 3.69 |
| Nitrate alone, with the settings of the shared kernel | 6.51 | 4.84 | 3.72 | 3.95 | 3.67 |
| Shared, all three in the same bottles | 6.51 | 4.84 | 3.72 | 3.98 | 3.68 |
| Shared, the other two at all stations but the hidden ones | 3.86 | 3.75 | 3.52 | 3.67 | 3.68 |
| Shared, the other two also at the hidden stations | 2.40 | 2.28 | 1.98 | 2.07 | 2.04 |
| Straight line from temperature and salinity | 2.75 | 2.45 | 2.40 | 2.36 | 2.35 |
| RBF on temperature and salinity | 1.51 | 1.39 | 1.14 | 1.11 | 1.08 |

- **The same bottles** bring nothing at a new station, as the theory says for small noise (autokrigeability). With 8 µmol/kg of extra noise on the nitrate (24 stations), sharing cleans the measured bottles (2.77 alone, 2.02 shared), but not the guess at a new station (4.14 and 4.16).
- **The matrix between the outputs** says that temperature and salinity explain 67 % of the nitrate at the same place, which promises an error 0.57 times as large. It is 0.56 with 60 stations, and 0.37 with three. The correlations change with the depth, and one matrix can't follow. The plain correlations of all bottles do as well (1.86 with 60 stations), but promise far too much (0.15).
- **The RBF on temperature and salinity** has its length (1) and ridge (0.01) set by hand.

| File | What it is |
|---|---|
| `fits/share.json` | The numbers of the page, and the settings |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/share.mjs` | Every figure in one module: what the tutorial's page loads |
| `sensors.py` | The bottles, the shared kernel, its evidence, and the rivals |
| `share.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The proof with random numbers, and the formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-two-sensors reports/kern-water-bottles
pixi run dvc repro reports/kern-two-sensors/dvc.yaml      # the numbers (two minutes on four cores) and every figure
cp reports/kern-two-sensors/html/share.mjs ../kernellib/docs/kern/figures/
```
