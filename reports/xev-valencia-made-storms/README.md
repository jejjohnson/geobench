# Made storms for València

The fits and figures of tutorial 15.4 of the extremes series in pyrox (`docs/xtreme/xev_poisson_sampling.md`): how to make the events of an inhomogeneous Poisson process. The rate is the seasonal one of `xev-valencia-rain-season`, 2.57 storms a year with a peak of 6.9 in early October.

| 200,000 years, made by | Largest error of a month | Storms of the whole year |
|---|--:|--:|
| inversion, on a clock with 365 steps | 0.7 % | right |
| thinning, with a ceiling 5 % above the peak | 1.3 % | right |
| thinning, with a ceiling at 5 storms a year | −21 % (October) | −6 % |
| inversion, on a clock with 4 steps | +157 % (July) | −13 % |

| Two storms of the same year within | 3 days | 7 days | 14 days | 30 days |
|---|--:|--:|--:|--:|
| seasonal rate | 7 % | 15 % | 25 % | 39 % |
| constant rate | 5 % | 11 % | 20 % | 33 % |
| the record | 11 % | 19 % | 30 % | 40 % |
| usual for 88 years | 3 to 13 % | 9 to 22 % | 18 to 33 % | 31 to 48 % |

What came out:

- **Both samplers are exact.** Thinning keeps 36 % of its candidates with a ceiling 5 % above the peak, 13 % with a ceiling at 20, and 81 % with a ceiling for each month.
- **A ceiling that is too low gives no error message.** The storms above it are missing.
- **The error of a share falls with the root of the number of made years:** 3.5 points with 100, 1.1 with 1,000, 0.4 with 10,000.
- **An instrument that sees half of the storms from September to November sees a Poisson process too:** 1.94 storms a year, and their variance is 1.00 times the mean.

| File | What it does |
|---|---|
| `made.py` | The clock, and the two samplers of pyrox-xtreme for one year at a time |
| `fit.py` | Everything the page says. Half a minute |
| `check.py` | The same questions with a number of storms for each hour, without either sampler. By hand |
| `draw.py`, `storms.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-made-storms/html/poisson_sampling.mjs ../pyrox/docs/xtreme/figures/
```
