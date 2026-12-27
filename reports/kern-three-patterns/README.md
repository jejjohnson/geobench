# Three patterns of the warm layer, and other kernels made of features

The figures and numbers of tutorial 2.4 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-basis/): a list of functions and their weights make a kernel. The data is the temperature of [`kern-ligurian-sea/`](../kern-ligurian-sea/).

- **Waves of a year** become the periodic kernel with the right weights: for a length of 0.5, three waves are wrong by at most 0.078, and six by 0.002.
- **Sines on a box** become an RBF, but not at the wall. If the box ends where the data end, the error stays at 1. With a box that is three lengths wider, 20 sines have an error of 0.0001.
- **Polynomials** become an RBF too, if we keep all their weights and not only the diagonal.
- **Patterns** of 42 old profiles (10 to 400 m): we see 10 and 50 m of 51 later cruises, and guess the other eight depths.

| Method | Error at the hidden depths |
|:--|--:|
| mean profile | 1.01 °C |
| straight line over doublings of the depth, and the reading of 50 m for all depths below | 0.81 |
| RBF over doublings, with or without an amplitude | 0.71, 0.70 |
| 1, 2, 3 patterns | 0.79, 0.66, 0.61 |

| File | What it is |
|---|---|
| `fits/basis.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/basis.mjs` | Every figure in one module: what the tutorial's page loads |
| `basis.py` | The features, their weights, and the patterns |
| `basis.js` | The drawing code. The four pictures of a kernel are `recipe.js` of [`kern-ligurian-sea/`](../kern-ligurian-sea/) |
| `check.py` | Long lists against the kernels that they should become |

```bash
pixi run data-pull --recursive reports/kern-three-patterns reports/kern-ligurian-sea
pixi run dvc repro reports/kern-three-patterns/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-three-patterns/html/basis.mjs ../kernellib/docs/kern/figures/
```
