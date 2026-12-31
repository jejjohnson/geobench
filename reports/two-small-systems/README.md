# An epidemic and a drug from the same code

Can models of very different systems share their code? This report writes a flu wave and a drug in the blood with the same few functions (`geobench.tutorials.balances`), and tests both on real records. What each comparison should show was committed before the first score (`verdicts` in `configs/reports/two-small-systems.yaml`), and nothing was changed after it to make a comparison pass.

The plots are on the pages of the two benches in the browser of the docs: [the next four weeks of a flu wave](https://jejjohnson.github.io/geobench/apps/browser/#b-flu-weeks-ahead) and [the rest of the day after one dose](https://jejjohnson.github.io/geobench/apps/browser/#b-drug-hours-ahead).

```
epidemic    well ──(well × ill)──▶ ill ──(a share of ill)──▶ over it
drug        gut ──(a share of gut)──▶ blood ──(a share of blood)──▶ gone
```

| Comparison | Error | Rival's error | Expected | Came out |
|---|--:|--:|---|---|
| Flu, four weeks: stocks against "the same as last week" | 0.86 | 1.09 | win | win |
| Flu, one week only | 0.54 | 0.51 | no win | no win |
| Flu: the usual winter as the rival | 0.86 | 0.81 | no win | no win |
| Flu: exponential growth, when nobody runs out | 1.56 | 1.09 | no win | no win |
| Drug: stocks against the average of the other people | 0.84 mg/L | 1.14 mg/L | win | **no win** |
| Drug: the other people scaled to the early samples as the rival | 0.84 mg/L | 1.39 mg/L | no win | no win |
| Drug: stocks that see the dose only | 1.15 mg/L | 1.14 mg/L | no win | no win |
| Drug: no gut | 2.16 mg/L | 1.14 mg/L | no win | no win |

The flu errors are of the natural logarithm of a week's cases. A win is a lower error whose gain is larger than it varies between the held-out winters or people (`geobench.scores.rules.beyond_spread`).

What came out:

- **The code is shared, and the test found no reason to split it.** The balance, the time stepping, the fit and the use of the other cases are the same functions for both. What is written for one system is its flows and what is measured of them, about ten lines each. Three of the four flows also use the same rule, a fixed share of a stock per unit of time.
- **The epidemic passes its test, against a weak rival.** The average shape of the other winters is as good or better.
- **The drug does not pass its test.** Its error is a quarter lower than the rival's and lower for 8 of 12 people, but person 10 is much worse, and the gain then varies more (0.58) than it amounts to (0.11).
- **The other winters include later ones**, for the stocks and for the usual winter alike. This tests the methods against each other and is not a record of forecasts that anybody could have made then.

After the first score, two samples taken shortly before hour 12 moved to the part "twelve hours or later" of the drug's bench, and the errors by hour were added. No comparison in the table uses either.

| File | What it is |
|---|---|
| `epidemic.py` | The stage `epidemic`: 64 waves (16 states, four winters), each stopped after 3 to 11 weeks |
| `drug.py` | The stage `drug`: twelve people, each seen for the first two and a half hours |
| `geobench.tutorials.benches` | How a guess is scored, and which gain counts as a win |
| `../../results/metrics/browser/{flu-weeks-ahead,drug-hours-ahead}.json` | Every score |

Both together take about a minute on one core and read less than 1 MB: `configs/records/german_influenza.yaml` (Robert Koch-Institut, CC BY 4.0) and `configs/records/theophylline.yaml` (MIT), which say where the files come from.
