# The edge of the sea ice

The data, fits and figures of tutorial 16.1 of the GP series in pyrox (`docs/gp/gp_layers.md`): a deep Gaussian process of two layers, each written with inducing points or with random waves. The readings are the share of the sea that ice covers in a square of 2,000 km around Svalbard, on 15 March of ten years (2015 to 2024), from NOAA's daily OISST v2.1. A model reads 200 cells of a map and is scored on 4,000 others.

| Model | Average error | Log score | 90 % ranges that hold |
|---|--:|--:|--:|
| one layer, exact GP | 5.4 % | 0.86 | 90 % |
| one layer, 80 inducing points | 6.7 % | 0.76 | 91 % |
| one layer, 40 waves | 12.8 % | 0.33 | 87 % |
| points, then points | 4.6 % | 1.23 | 94 % |
| points, then waves | 4.7 % | 1.20 | 93 % |
| waves, then points | 6.2 % | 0.65 | 88 % |
| waves, then waves | 6.0 % | 0.72 | 88 % |
| one layer in an S-curve that is given | 4.4 % | 1.44 | 93 % |

What came out:

- **Two layers beat one on all ten maps**, by 0.37 nats a cell. The hidden number is about the distance to the ice edge, and the second layer is about an S-curve.
- **Points in the first layer matter, the second layer doesn't.** Random waves have no variance left for what they miss, and the second layer isn't told.
- **The S-curve written by hand is better than the learned one**, by 0.6 nats with 50 readings and by 0.1 with 400.
- **More layers or two hidden numbers change nothing** (1.22 with three layers, 1.17 with five, 1.25 with two numbers). Without a linear part in the inner layers, the error is 6.4 % with two layers and 12.3 % with five.

| File | What it is |
|---|---|
| `data/ice.npz` | The ten maps, from `fetch_data.py`, which names the source. No login is needed |
| `fits/kinds.json`, `fits/numbers.json` | The scores of every fit: the kinds of layer, and the numbers of readings, weights, layers and hidden numbers |
| `fits/one.npz` | 15 March 2020 on a grid and along a section, and the two layers of a stack |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/layers.mjs` | Every figure in one module: what the tutorial's page loads |
| `layers.js` | The drawing code, without the numbers. It computes one layer and the draws from the prior in the browser |
| `model.py` | The map, the readings, the models and their scores |
| `check.py` | The readings, the layers and the scores against dense formulas |

```bash
pixi run data-pull --recursive reports/gp-ice-edge
pixi run dvc repro reports/gp-ice-edge/dvc.yaml      # 260 fits (about 13 minutes on four cores) and every figure
```

The environment (`pyproject.toml`, `uv.lock`) is for both reports of chapter 16. pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ice-edge/html/layers.mjs ../pyrox/docs/gp/figures/
```
