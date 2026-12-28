# New lava on La Palma

The figures and numbers of tutorial 7.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-change/): anomalous change detection. The data are two Sentinel-2 images of the west of La Palma (21 August 2021 and 18 April 2022, 99,829 pixels of 40 m on land, five bands), before and after the eruption of 2021. Between them the season changes nearly every pixel.

| Share found with 5 % false alarms | Planted changes (ten draws) | The lava (ten draws) | The lava, learned without it (five draws) |
|:--|--:|--:|--:|
| After image alone | 0.05 | 0.02 | 0.14 |
| Difference | 0.35 | 0.88 | 0.93 |
| Prediction of one image from the other, line | 0.63 | 0.50 | 0.86 |
| Prediction, kernel ridge | 0.69 | 0.42 | 0.80 |
| Score of the pair, normal distributions | 0.74 | 0.65 | 0.85 |
| Score of the pair, kernel | 0.74 | 0.35 | 0.76 |
| Real or shuffled pairs, kernel ridge | 0.84 | 0.25 | 0.49 |

- **Planted changes** are pixels that swap their after values, at least 250 m from the lava. "Real or shuffled" learns from pairs that are made in the same way, so this test suits it.
- **The lava** is 5 % of the pixels that we learn from, so the methods learn it as a normal change. It is also a large change, which suits the difference.
- **The outline of the lava** (8.4 km²) comes from five other images: plants in one of two earlier ones, none in three later ones, and the largest connected piece.
- **The settings** of the kernels are chosen by telling other real pairs from shuffled ones, without a known change.

| File | What it is |
|---|---|
| `data/island.npz` | The two images, the land and the outline of the lava, tracked with DVC. `fetch_data.py` got them from Element 84's public copy on AWS |
| `fits/change.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/change.mjs` | Every figure in one module: what the tutorial's page loads |
| `change.py` | The scores, and the choice of the settings |
| `change.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The scores against cases with a known answer |

```bash
pixi run data-pull --recursive reports/kern-new-lava
pixi run dvc repro reports/kern-new-lava/dvc.yaml      # the numbers and every figure, three minutes
cp reports/kern-new-lava/html/change.mjs ../kernellib/docs/kern/figures/
```
