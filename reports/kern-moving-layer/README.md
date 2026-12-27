# A warm layer that moves up and down

The figures and numbers of tutorial 6.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-bend/): PCA, kernel PCA, and the way back. The data are daily temperature profiles from eight moorings on the equator in the Pacific (TAO/TRITON, 16 depths down to 300 m). We learn from 770 profiles before 2005, choose the settings on 500 of 2005 to 2007, and test on 633 from 2008 on.

| Error of the rebuilt profile, °C; components | 1 | 2 | 3 | 4 | 6 | 8 |
|:--|--:|--:|--:|--:|--:|--:|
| PCA, straight way back | 1.40 | 0.75 | 0.59 | 0.38 | 0.23 | 0.16 |
| PCA, curved way back (kernel ridge) | 1.22 | 0.57 | 0.40 | 0.31 | 0.19 | 0.14 |
| Kernel PCA, straight way back | 1.40 | 0.79 | 0.67 | 0.53 | 0.33 | 0.25 |
| Kernel PCA, curved way back | 1.23 | 0.58 | 0.41 | 0.32 | 0.20 | 0.16 |

- **The way back** brings the gain, not the kernel in the components. The best kernel is always the longest that we allowed (45 °C), whose first two components are nearly those of PCA.
- **With 2 °C of noise** on every thermometer two components are best (1.0 °C), since more of them bring the noise back. The settings are chosen with the clean profiles, which one has only because the noise was added here.
- **Where kernel components help:** the depth of the warm layer (20 °C) as a straight line in 16 components is 12.7 m off for PCA, which has no more than 16, and 6.6 m for kernel PCA. With 64 it is 3.2 m.

| File | What it is |
|---|---|
| `data/profiles.npz` | The profiles, tracked with DVC. `fetch_data.py` got them from NOAA's CoastWatch server |
| `fits/layer.json` | The numbers of the page, and the settings |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/bend.mjs` | Every figure in one module: what the tutorial's page loads |
| `layer.py` | The profiles, the components, and the two ways back |
| `bend.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The components and the ways back against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-moving-layer
pixi run dvc repro reports/kern-moving-layer/dvc.yaml      # the numbers (half a minute on four cores) and every figure
cp reports/kern-moving-layer/html/bend.mjs ../kernellib/docs/kern/figures/
```
