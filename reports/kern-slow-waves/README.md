# Slow waves and an attention head

The figures and numbers of tutorial 5.5 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-attention/): a kernel smoother that learns whom to listen to, which is one attention head. It guesses the sea level between Hawaii and Mexico (180° W to 125° W, 8° N to 36° N, 6,324 cells of 0.5°) eight weeks later. It learns from 253 pairs of weekly maps of 2018 to 2022, and the test is on 96 pairs of 2023 and 2024. The gradient is written by hand in `waves.py`, so no deep learning library is needed.

| Method | Numbers | Error, cm |
|:--|--:|--:|
| Nothing changes | 0 | 8.80 |
| Always the mean | 0 | 8.03 |
| Nothing changes, but weaker | 1 | 7.43 |
| Kernel smoother, 3° (chosen on the first years) | 2 | 7.26 |
| Attention, shift linear in the latitude | 11 | 6.33 |
| Attention | 27 | 6.29 |
| Attention, two heads | 54 | 6.29 |
| Ridge regression on the 203 values around each place, one for each latitude | 11,571 | 6.34 |

- **What it learned.** The head looks to the east: 5.9° at 13° N, 2.8° at 22° N, 1.5° at 31° N. As a speed (5.9 cm/s at 22° N) this is close to the shift with the best correlation (5.3) and to long Rossby waves with c₁ = 2.7 m/s (5.1). South of 9.5° N the head is slower than both.
- **Cheaper.** The 10 largest shares of each row give 6.30 cm. The best matrix of rank 10 gives 7.94, of rank 300 6.40. Random Fourier features need more than 10,000, although the sum of the shares isn't allowed to fall below half of its median.

| File | What it is |
|---|---|
| `data/level.npz` (DVC) | 365 weekly maps, millimetres, from NOAA's `nesdisSSH1day` on CoastWatch's ERDDAP |
| `fetch_data.py` | Gets them again, by hand (about five minutes, the server is often busy) |
| `fits/waves.json` | The numbers of the page, and the matrices of the heads |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/attention.mjs` | Every figure in one module: what the tutorial's page loads |
| `waves.py` | The maps, the attention with its gradient, the rivals and the cheaper versions |
| `attention.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The gradient against differences, and made-up waves with a known speed |

```bash
pixi run data-pull --recursive reports/kern-slow-waves
pixi run dvc repro reports/kern-slow-waves/dvc.yaml      # the numbers (three minutes on four cores) and every figure
cp reports/kern-slow-waves/html/attention.mjs ../kernellib/docs/kern/figures/
```
