# Telco Customer Churn — Prediction

Predicting which telecom customers leave, and — more importantly — stating honestly how much
confidence that prediction carries.

## Summary

This model predicts customer churn for a telecom using 30 features from 7,043 customers. It does
not answer in binary yes/no; it reports a probability.

It gets **80.7%** of test customers right, against **73.5%** for simply assuming nobody ever
churns. Their 95% confidence intervals — **[78.6%, 82.7%]** and **[71.1%, 75.7%]** — do not
overlap, so that gap is a real improvement rather than an accident of how the test set was drawn.

Accuracy hides who it fails. Recall is **56.7%**: of the 374 customers who actually left, it
flagged 212 and **missed 162 with no warning at all**.

The 0.5 cut-off is a default, not a decision. Lowering it to 0.3 would catch 282 churners instead
of 212, at the price of 543 flags instead of 322 and an accuracy of 74.9% that stops being
distinguishable from the baseline — a business judgement about what a lost customer costs against
a wasted retention discount, documented here rather than hidden.

Two limits are stated rather than glossed. A decision tree scored **79.4%**, and its interval
**[77.2%, 81.4%]** overlaps the logistic model's, so **neither can be called better than the
other** — McNemar's paired test (p = 0.2150) does not overturn that. And the coefficients are not
individually readable, because `TotalCharges` is `tenure × MonthlyCharges` at **r = 0.9996**.

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Then run the notebooks **in order** — `churn_01` → `churn_02` → `churn_03` → `churn_04`.

**Notebook 2 must run before notebooks 3 and 4.** Only the raw CSV is committed; the four split
files (`X_train`, `X_test`, `y_train`, `y_test`) are deliberately not in the repository, because
`churn_02` regenerates them deterministically from the raw data with `random_state=42`. Notebooks
3 and 4 read those files, so they will fail on a fresh clone until notebook 2 has been run once.

Every notebook here was executed top to bottom in a fresh kernel with no errors, and every figure
quoted on this page came out of that run. Versions are pinned in `requirements.txt`.

## Data

IBM Telco Customer Churn — **7,043 customers, 21 columns**. Base churn rate: **26.54%**
(1,869 of 7,043).

IBM describes it as a **fictional** telecoms company serving home phone and internet customers
in California. It is modelled rather than collected, which is worth stating plainly: the
relationships in it are realistic and internally consistent, but no claim here is a finding
about a real customer base.

Source: [`IBM/telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d),
licensed **Apache-2.0**. The CSV is redistributed here unmodified under that licence.

## Method

| | Notebook | What it does |
|---|---|---|
| 1 | `notebooks/churn_01_explore.ipynb` | Base rate, conditional churn by contract and tenure, data defects |
| 2 | `notebooks/churn_02_prepare.ipynb` | Encoding to 30 features, stratified 80/20 split, four files saved |
| 3 | `notebooks/churn_03_model.ipynb` | Logistic regression and decision tree against the baseline |
| 4 | `notebooks/churn_04_evaluate.ipynb` | Confusion matrix, precision/recall, threshold sweep, Wilson intervals, McNemar, 30 resplits |

## Exploration findings

| measure | value |
|---|---|
| base rate P(churn) | **0.26537** (1,869 / 7,043) |
| P(churn \| month-to-month) | **0.42710** (3,875 rows) — **1.61x the base rate** |
| P(churn \| one year) | **0.11270** (1,473 rows) — 0.42x base |
| P(churn \| two year) | **0.02832** (1,695 rows) — **0.11x base**, one-ninth the month-to-month rate |
| mean tenure by outcome | stayed **37.57** months · left **17.98** months |
| `TotalCharges` defect | stored as text; **11 blanks**, `isna()` reported **0** |
| the 11 blanks | all `tenure == 0`, all `Churn == "No"` — never billed, so blank means **zero** |
| after `.fillna(0)` | rows still **7,043**, churn still **0.26537** — nothing deleted |

**Does one-hot encoding lose a group?** No — it costs a column, not a group. The dropped
reference category remains fully represented as zeros across its siblings, and its rates are
recoverable from the encoded matrix:

| group | churn | n |
|---|---|---|
| Female (`gender_Male == 0`) | 0.26921 | 3,488 |
| Male | 0.26160 | 3,555 |
| Bank transfer (all 3 payment columns == 0) | **0.16710** | 1,544 |

Identical to the raw text columns. **Gender's gap is 0.8 percentage points against Contract's 40**
— which is why gender carries almost no weight in the fitted model.

## Model results

| model | accuracy | churners caught | churners missed | false alarms |
|---|---|---|---|---|
| baseline "nobody churns" | 0.7346 | 0 of 374 | 374 | 0 |
| **logistic regression** (scaled) | **0.8070** | **212** | 162 | 110 |
| decision tree (`max_depth=5`) | 0.7942 | 202 | 172 | 118 |

Confusion matrix, logistic: `[[925, 110], [162, 212]]` on 1,409 test customers.

### The three comparisons

Every accuracy carries a 95% Wilson confidence interval. A comparison is only meaningful if the
two intervals **do not** overlap — otherwise the gap could be an accident of which 1,409 customers
landed in the test set.

| comparison | intervals | overlap? | verdict |
|---|---|---|---|
| logistic **0.8070** vs baseline **0.7346** | [0.7855, 0.8267] vs [0.7109, 0.7570] | **no** | logistic is genuinely better |
| tree **0.7942** vs baseline **0.7346** | [0.7723, 0.8145] vs [0.7109, 0.7570] | **no** | tree is genuinely better |
| logistic **0.8070** vs tree **0.7942** | [0.7855, 0.8267] vs [0.7723, 0.8145] | **yes** | **not established on this test set** |

Both models beat doing nothing.

### Logistic against the tree, tested two further ways

Overlapping intervals are a blunt instrument, so the question was pressed harder:

- **McNemar's paired test** on the same 1,409 customers: the models agree on 1,221 and disagree
  on **188**, logistic winning **103** of those to the tree's **85**. **p = 0.2150 — not
  significant.**
- **30 different random 80/20 splits**, refitting both models each time: **logistic wins 29, the
  tree wins 1.**

Those answer different questions and both are true. Logistic is the better bet for this data — it
wins nearly every resample — but **a single test set of 1,409 customers cannot establish the
difference at conventional significance**, so this evaluation does not claim it. The gap on the
reported split is **18 customers**.

⚠️ The logistic-vs-tree gap is **1.28 points**, and it is **not** a demonstrated difference: the
Wilson intervals overlap (**[0.7855, 0.8267]** vs **[0.7723, 0.8145]**), so neither model can be
called better than the other on this test set.

### A coefficient is not an effect

`MonthlyCharges` fits at **−0.920** while raw churn rises 0.1093 → 0.3329 across its quartiles.
The cause is measurable: `TotalCharges` against `tenure × MonthlyCharges` gives **r = 0.9996**, so
the three features share information and the signs become unreadable. Predictions stay sound;
individual coefficients do not.

## What this project is about

A churn model that reports "80% accurate" and stops there is not worth much — with a 26.54% base
rate, predicting "nobody churns" scores 73.46% and is useless.

So the evaluation matters more than the model. Notebook 4 reports every accuracy with a **Wilson
95% confidence interval, implemented by hand** and checked against a known answer (50 of 100
successes must give 0.4038–0.5962) before it was trusted with real numbers. That interval is what
turns "logistic beat the tree" into "the intervals overlap, so that cannot be claimed" — which is
the finding.

## Limitations and next steps

- **Cross-validation is the conspicuous absence.** Every headline number rests on a single 80/20
  draw. The 30-resplit comparison is a step in that direction, not a substitute.
- **Coefficients are not interpretable** at r = 0.9996 collinearity; dropping one collinear
  feature would be the first fix.
- **The threshold is documented, not optimised.** Choosing it properly requires the cost of a lost
  customer against the cost of a wasted discount — a business input this project does not have.

## Notes

- **No personal data.** The dataset describes a fictional company; it holds no real customer
  records, and no names, addresses, contact details or account identifiers of any kind.
- **Licensing.** The notebooks, README and other original work here are
  **© 2026 Hanspal Singh — all rights reserved.** No licence is granted for reuse; please ask
  if you would like to use any of it.
  This does **not** cover `data/Telco-Customer-Churn.csv`, which is IBM sample data
  redistributed unmodified from
  [`IBM/telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d)
  under the **Apache License, Version 2.0**.
