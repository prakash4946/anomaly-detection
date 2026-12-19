# Anomaly Detection — Isolation Forest from Scratch

Detect anomalous transactions with an isolation forest (Liu, Ting &
Zhou, 2008) implemented from scratch in numpy.

## Problem

Flag rare, unusual transactions (potential fraud) without labelled
examples of every fraud pattern. Isolation forests exploit the idea
that anomalies are *few and different*, so random recursive
partitioning isolates them in fewer splits than normal points.

## Approach

- **Data (synthetic, honestly labelled):** 10,000 transactions over 6
  features (log amount, hour-of-day sin/cos, merchant risk,
  transactions in the last hour, distance from home). Normal points
  come from a correlated Gaussian; 5% anomalies are injected in three
  fraud-like flavours (large amount far from home; odd-hour bursts;
  high-risk merchant + large amount at night).
- **Model:** 200 isolation trees on subsamples of 256 points, random
  feature/split at each node, max depth ⌈log₂256⌉ = 8. Anomaly score
  `s(x) = 2^(−E[h(x)]/c(256))` with the paper's path-length
  normalising constant `c(n)`.
- **Evaluation:** stratified 60/20/20 train/validation/test split.
  The forest is fit unsupervised on train, the decision threshold is
  chosen by maximising F1 on validation, and metrics are reported
  once on the held-out test set.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

## Results (actual run, seed 42 — see `results.json`)

| Metric (test set, 2,000 txns, 100 anomalies) | Value |
|---|---|
| Precision | **0.888** |
| Recall | **0.950** |
| F1 | **0.918** |
| ROC AUC | **0.999** |
| Confusion (TP/FP/FN/TN) | 95 / 12 / 5 / 1888 |
| Threshold (from validation) | 0.546 |

Mean anomaly score was 0.608 for injected anomalies vs 0.429 for
normal transactions. These numbers are high because the injected
anomalies are well separated from the normal distribution — see
limitations.

## Limitations

- Injected anomalies are cleaner and more separable than real fraud,
  which adapts to detectors and overlaps normal behaviour; expect far
  lower precision at 5% prevalence in production, where prevalence is
  usually much lower still.
- Threshold selection used labelled validation data; a fully
  unsupervised deployment must pick a threshold from an assumed
  contamination rate or an alert budget instead.
- No concept-drift handling, no per-user behavioural baselines, and
  the pure-Python tree traversal would need vectorising (or
  scikit-learn's `IsolationForest`) at production scale.
