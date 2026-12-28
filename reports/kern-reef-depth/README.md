# The depth of a reef

The figures and numbers of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/) [9.3, a network inside the kernel](https://jejjohnson.github.io/kernellib/kern-reef/) and [9.4, the kernel inside a network](https://jejjohnson.github.io/kernellib/kern-wide/). The data are the colours of the sea off Key Largo in a Sentinel-2 image of 26 January 2020 and the surveyed depth, in cells of 60 m (82,322 of them). We learn from 100 to 1,000 cells and test in squares of 2.5 km that were hidden as a whole.

| Means of ten draws | 100 soundings | 300 | 1,000 |
|:--|--:|--:|--:|
| Colours, four learned lengths | 1.28 m | 0.93 m | 0.75 m |
| Colours, a network | 1.19 m | 0.89 m | 0.73 m |
| The network, trained without hidden squares | 1.49 m | 1.05 m | 0.71 m |
| Logarithms, four learned lengths | 0.85 m | 0.80 m | 0.62 m |
| Logarithms, a network | 0.92 m | 0.76 m | 0.61 m |

- **On another day**, the same kernels are wrong by 1.6 to 4.9 m (300 soundings).
- **A plain network** with one hidden layer, trained by gradient descent, comes closer to its tangent kernel when it gets wider: they differ by 0.34 m with 16 units and by 0.10 m with 4,096 (300 soundings, five draws). Its tangent kernel moves by 97 % in the training with 16 units, and by 1 % with 4,096. The error in the hidden squares hardly depends on the width (0.85 to 0.90 m).

| File | What it is |
|---|---|
| `data/reef.npz` | Four images and the depth, tracked with DVC. `fetch_data.py` got them from public buckets on AWS |
| `fits/inputs.json`, `wide.json` | The numbers of the two pages |
| `html/<figure>.html`, `html/reef.mjs`, `wide.mjs` | One figure a file, and the module that each tutorial loads |
| `reef.py` | What both pages share: the cells, their colours, and the split by squares |
| `inputs.py`, `reef.js` | The fits and the figures of 9.3 |
| `wide.py`, `wide.js` | The fits and the figures of 9.4 |
| `check.py` | The kernels, the gradients and the descent against cases with a known answer |

The fits run in their own environment (`needs.txt`), since they need JAX. Each of the two takes three minutes on four cores.

```bash
pixi run data-pull --recursive reports/kern-reef-depth
pixi run dvc repro reports/kern-reef-depth/dvc.yaml
cp reports/kern-reef-depth/html/*.mjs ../kernellib/docs/kern/figures/
```
