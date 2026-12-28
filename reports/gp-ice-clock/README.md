# A clock in the ice?

The data, fits and figures of tutorial 17.1 of the GP series in pyrox (`docs/gp/gp_evidence.md`): the evidence, leave-one-out, and why they disagree. The readings are the oxygen isotopes (δ¹⁸O) of the ice core NGRIP in Greenland, averaged over 20 years. The question is an old one: do the warm events of the last ice age come with a period of 1,470 years?

**A clock against red noise**, from 50 to 30 thousand years ago (1,000 readings). The clock is a cosine and a sine with a prior spread of 1 ‰ for each weight. Gains in nats:

| | Evidence | Leave-one-out, summed over all readings |
|---|--:|--:|
| period 1,470 years | −0.71 | +0.01 |
| the same, prior spread 0.1 ‰ | +0.21 | +0.01 |
| the same, prior spread 0.2 ‰ | +0.47 | +0.02 |
| the same, prior spread 10 ‰ | −5.14 | +0.01 |
| the same, prior spread 100 ‰ | −9.74 | +0.01 |
| the best of 300 periods | +1.33 (1,520 years) | +0.20 (600 years) |
| any period from 500 to 6,000 years | −1.06 | |
| period 1,470 years, from 60 to 10 thousand years ago (2,500 readings) | −2.53 | −0.04 |

**A clock that was put in**: red noise with the fitted settings and a clock of 1,470 years, 500 made-up cores for each height, scored with the settings they were made with:

| Height | Evidence says yes | its median gain | Leave-one-out says yes | its median gain | Evidence for any period says yes (every third period) |
|--:|--:|--:|--:|--:|--:|
| 0 | 4 % | −2.3 | 18 % | −0.03 | 7 % |
| 0.5 ‰ | 42 % | −0.4 | 58 % | +0.02 | 17 % |
| 1 ‰ | 98 % | +6.1 | 90 % | +0.20 | 79 % |
| 2 ‰ | 100 % | +32.4 | 100 % | +0.96 | 100 % |

**Settings from three scores**, judged on hidden pieces in ten windows of 5,000 years, every piece hidden once in one of five turns (log score of a hidden reading, red noise):

| Settings from | 20 years hidden | 200 years | 1,000 years |
|---|--:|--:|--:|
| the evidence | −1.287 | −1.518 | −1.830 |
| leave-one-out | −1.289 | −1.525 | −1.852 |
| leaving out pieces of 200 years | −1.322 | −1.517 | −1.901 |

What came out:

- **Leave-one-out barely rewards a clock.** The readings next to a hidden one know already how warm it was. A clock as high as the spread of the whole record is worth one nat in 1,000 readings. It also says yes without a clock more often (18 % against 4 %), so its two columns can't be compared one to one.
- **The evidence is slightly against a clock** for a prior spread of 1 ‰, and slightly for one below 0.5 ‰: even its sign is a matter of the prior spread.
- **For the settings it makes little difference.** With red noise, the evidence is better than leave-one-out by 0.006 ± 0.006 nats a reading for pieces of 200 years and by 0.02 ± 0.02 for 1,000 years (standard error between the ten windows); over all four kernels, by 0.026 ± 0.009 and 0.05 ± 0.03, mostly from the smoother ones. Leaving out pieces to fit is no better at pieces of its own length, and worse at the others.

| File | What it is |
|---|---|
| `data/ngrip.npz` | The core over 60,000 years, from `fetch_data.py`, which names the source. No login is needed |
| `fits/clock.json` | The gain of a clock for each period and prior spread (`clock.py`) |
| `fits/planted.json` | The made-up cores (`planted.py`) |
| `fits/chain.json` | The gain after each reading, averaged over 200 random orders (`chain.py`) |
| `fits/hide.json` | The hidden pieces, a row for each fit, and the error by the length of a missing piece (`hide.py`) |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/evidence.mjs` | Every figure in one module: what the tutorial's page loads |
| `ice.js` | The drawing code, without the numbers. The missing piece and the evidence of a clock are computed in the browser |
| `model.py` | The kernels, from kernellib, the three scores and the fits |
| `check.py` | The short formulas against gaussx, dense algebra and a solve for each piece |

```bash
pixi run data-pull --recursive reports/gp-ice-clock
pixi run dvc repro reports/gp-ice-clock/dvc.yaml      # every fit (five minutes) and every figure
```

The stages use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ice-clock/html/evidence.mjs ../pyrox/docs/gp/figures/
```
