# Minima: cold nights and low flows in Zaragoza

The fits and figures of tutorial 2.3 of the extremes series in pyrox (`docs/xtreme/xev_minima.md`): minima. We take the coldest night of 75 winters at Zaragoza airport and the lowest flow of the Ebro in 78 years, flip their sign, and fit the GEV of tutorial 1.1. Then we ask what a law of maxima doesn't know about them: where the year has to be cut, and that a river can't run below zero.

The nights are NOAA's (GHCN-Daily, SP000009434). NOAA has no February in 14 of the winters, and there AEMET's coldest night of the month stands in (station 9434). The flow is that of the ministry's yearbook of gauges (MITECO, gauge 9011). The first figure is GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), upside down.

| Minimum | Law | Once in 100 years |
|---|---|--:|
| coldest night, 1952 to 2026 | GEV of −x | −10.8 °C (−13.0 to −9.7) |
| the same, 1952 to 1988 | GEV of −x | −12.4 °C (−17.5 to −10.4) |
| the same, 1989 to 2026 | GEV of −x | −9.3 °C (−12.2 to −8.2) |
| lowest 7-day flow, 1960 to 2021 | GEV of −x | 13.4 m³/s (7.2 to 15.8) |
| | the same, with a floor at zero | 13.6 m³/s (9.6 to 15.8) |
| | GEV of −log x | 13.8 m³/s (9.4 to 16.3) |
| the same, 1944 to 1959 | GEV of −x | 3.7 m³/s (−16.6 to 9.4) |
| | with a floor at zero | 7.3 m³/s (4.0 to 9.9) |

The river's record, checked before it was fitted:

| Years | What the gauge has | Used |
|---|---|---|
| 1913 to 1930 | the height stands at the zero mark for 469 days, and 7 of the 18 lowest 7-day flows are the 15.08 m³/s of that mark; 1929 lacks its summer | no |
| 1931 | one day of zero, at the same height as its neighbours with 9 m³/s | no |
| 1932 to September 1943 | no days | no |
| 1944 to 1959 | every day; before Yesa's reservoir filled | apart |
| 1960 to 2021 | every day | yes |

Where the record overlaps with CAMELS-ES (1992 to 2019), which the first version of this report used in steps of 4.7 m³/s, the 100-year flow with a floor is 15.4 m³/s, and it was 16.2.

On 300 simulated records, from a law with a floor whose 100-year flow is 12.7 m³/s:

| Years | Law | Truth inside the 90 % range | Ranges that go below zero | Typical error |
|--:|---|--:|--:|--:|
| 28 | GEV of −x | 84 % | 94 % | 6.8 m³/s |
| | with a floor at zero | 92 % | 0 % | 2.4 m³/s |
| | GEV of −log x | 91 % | 0 % | 3.2 m³/s |
| 62 | GEV of −x | 89 % | 28 % | 2.9 m³/s |
| | with a floor at zero | 93 % | 0 % | 1.8 m³/s |
| | GEV of −log x | 93 % | 0 % | 2.2 m³/s |

What came out:

- **Cut the year where the minimum can't be.** With years that start in January, 13 winters give two minima and 13 give none.
- **The level itself hardly notices:** −11.0 °C with calendar years, −10.8 °C with winters.
- **Forgetting the flip isn't visible in the bulk.** The law of maxima fits the winters nearly as well (0.9 nats), but its 100-year night is 0.3 °C too warm and it rules out winters above 0.2 °C.
- **A river has a floor, and the law has to be told,** above all when the record is short: 28 years with the floor do better than 62 without it.
- **A long record isn't one record.** The mean of the lowest flows was 17.8 m³/s before 1960 and is 36.3 since. None of the 62 later years fell below the 10-year flow of the earlier ones, where 6 were expected.
- **The nights have warmed** by 0.45 °C in ten years. Of the 38 later winters, one passed the 10-year level of the first half, where 3.8 were expected.

| File | What it does |
|---|---|
| `fetch_data.py` | Gets the nights and cuts the river out of the yearbook (136 MB), by hand |
| `minima.py` | The two records, their minima, and the posterior on a grid |
| `fit.py` | Everything the page says about the records. A minute |
| `judge.py` | The three laws of the river on simulated records. Four minutes on four cores |
| `check.py` | The minima in three ways, and NUTS against the grid. By hand |
| `draw.py`, `ebro.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-ebro-minima/html/minima.mjs ../pyrox/docs/xtreme/figures/
```

Sources: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ, AEMET, and the Anuario de Aforos 2021-22 of the Ministerio para la Transición Ecológica y el Reto Demográfico (MITECO), https://www.miteco.gob.es/es/agua/temas/evaluacion-de-los-recursos-hidricos/sistema-informacion-anuario-aforos.html, which may be reused when the source is cited.
