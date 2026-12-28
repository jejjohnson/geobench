# A Gaussian process for each pixel of a satellite image

The data, fits and figures of tutorial 15.1 of the GP series in pyrox (`docs/gp/gp_batch.md`): many Gaussian processes at once, how to run them as a batch, and which settings they should share. The observations are the vegetation index of a box of 5 × 5 km in southwest Kansas, from 70 passes of Sentinel-2 in 2023, in pixels of 40 m. Clouds leave 36 to 47 clear looks at each of the 16,384 pixels.

Spells of two clear passes in a row are hidden and predicted, on 1,024 pixels (40,501 hidden looks). `hide.py` averages over the settings of the group with the exact density of the mixture.

| Looks at a pixel | Settings | Typical error | Nats per look | 90 % ranges that hold |
|--:|---|--:|--:|--:|
| 34 | shared by all | 0.077 | 1.13 | 93 % |
| | its own | 0.078 | 1.20 | 92 % |
| | its own, from a group | 0.077 | 1.21 | 92 % |
| 11 | shared by all | 0.132 | 0.68 | 90 % |
| | its own | 0.132 | 0.67 | 89 % |
| | its own, from a group | 0.132 | 0.71 | 91 % |
| 6 | shared by all | 0.166 | 0.46 | 91 % |
| | its own | 0.175 | 0.18 | 85 % |
| | its own, from a group | 0.168 | 0.46 | 90 % |

What came out:

- **The settings hardly change the curves, but they change the error bars.** The group is the best or as good as the best for any number of looks.
- **The memory of the pixels is a map of the fields**, although no pixel knows its neighbours. Fields that are cut several times forget in about 40 days, the grass in more than 100.
- **The same means in 94, 7.3, 1.0 or 0.12 seconds** (4 cores): a loop in Python, a loop around a compiled function, a batch, and one factor for each of the 1,687 patterns of clouds. The two loops are timed on 64 pixels and multiplied.
- **A harvest is a rule here, not an observation**: the filled curve falls by more than 0.25 in 16 days. No crop map was compared.

The noise of a look (0.02) is not learned. It is about what two looks in winter differ by.

| File | What it is |
|---|---|
| `data/` | The index with nan under clouds, from `fetch_data.py`, which names the source. No login is needed |
| `fits/hide.json` | The test above, by fold |
| `fits/fields.npz`, `fits/fields.json` | Every pixel: its curve without gaps, the spread, its settings and its harvests; the shares of the group |
| `fits/speed.json` | The four ways to run the loop |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/batch.mjs` | Every figure in one module: what the tutorial's page loads |
| `circles.js` | The drawing code, without the numbers |
| `model.py` | One pixel, the batch, the table of evidences, and the group |
| `check.py` | The batch against single GPs, and the group on pixels drawn from two known kinds |

```bash
pixi run data-pull --recursive reports/gp-green-circles
pixi run dvc repro reports/gp-green-circles/dvc.yaml      # the fits (about three minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-green-circles/html/batch.mjs ../pyrox/docs/gp/figures/
```
