# The edge of a satellite's track

The figures and numbers of chapter 8 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/), on dependence: [8.1 HSIC](https://jejjohnson.github.io/kernellib/kern-link/), [8.2 fair regression](https://jejjohnson.github.io/kernellib/kern-forget/), [8.3 steered kernel PCA](https://jejjohnson.github.io/kernellib/kern-steer/) and [8.4 a penalty in a training](https://jejjohnson.github.io/kernellib/kern-train/). The data are 12 passes of the microwave sounder ATMS (NOAA-20) over the North Pacific in March 2023, 99,922 looks at the sea with 22 channels, and the water vapour of the GFS analysis next to each. What the instrument measures depends on its viewing angle, and the water vapour doesn't. We learn from the first six passes and test on the last six.

| Question | Answer |
|:--|:--|
| Does channel 3 depend on the angle? | Correlation 0.03, CKA 0.18. With 50 looks, HSIC says yes in 100 % of the tests, correlation in 8 % |
| Water vapour from four channels, stripes across the track | 1.31 mm without a penalty (error 2.98), 0.66 with HSIC as a penalty (3.12), 0.24 with the angle as an input (2.15) |
| Share of the angle that a kernel ridge finds in three components | All 22 channels: 66 % for kernel PCA, 11 % steered. Four channels: 59 and 63 % |
| The same for three numbers inside a network, four channels | 69 % without a penalty (error 2.71 mm), 5 % with CKA in the loss (2.78 mm) |

- **Neighbouring looks aren't independent**: in 9 of 12 single passes, a test "finds" a link between water vapour and angle.
- **The stripes** are the spread of the mean error in ten equal pieces of the track. In the last six passes the true water vapour is by chance about 2 mm higher at the left edge and 2 mm lower at the right one, so zero can't be reached by forgetting.
- **"The angle"** in the last two rows is the distance from the middle of the track. The settings of the kernel ridge are chosen on two passes that it has not seen.

| File | What it is |
|---|---|
| `data/track.npz` | The looks, tracked with DVC. `fetch_data.py` got them from NOAA's public buckets on AWS |
| `fits/link.json`, `forget.json`, `steer.json`, `train.json` | The numbers of the four pages |
| `html/<page>-<figure>.html` | One figure a file, that needs no network |
| `html/link.mjs`, `forget.mjs`, `steer.mjs`, `train.mjs` | The figures of a page in one module: what the tutorial loads |
| `track.py`, `track.js` | What the pages share: the looks, HSIC and CKA; the maps |
| `link.py`, `forget.py`, `steer.py`, `train.py`, and a `.js` next to each | The fits and the figures of a page. `train.py` runs in its own environment (`needs.txt`), since it needs JAX |
| `check.py` | The measures, the solves and the batches against cases with a known answer |

```bash
pixi run data-pull --recursive reports/kern-edge-of-track
pixi run dvc repro reports/kern-edge-of-track/dvc.yaml      # the numbers and every figure, about five minutes
cp reports/kern-edge-of-track/html/*.mjs ../kernellib/docs/kern/figures/
```
