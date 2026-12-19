"""Fit the isolation forest, tune the threshold, write results.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data import FEATURES, generate_transactions, split_data
from src.evaluate import best_threshold_by_f1, precision_recall_f1, roc_auc
from src.model import IsolationForest


def main() -> dict:
    data = generate_transactions()
    train, val, test = split_data(data)

    forest = IsolationForest(n_trees=200, subsample_size=256, seed=0).fit(train.X)
    val_scores = forest.score_samples(val.X)
    threshold = best_threshold_by_f1(val.y, val_scores)

    test_scores = forest.score_samples(test.X)
    metrics = precision_recall_f1(test.y, (test_scores >= threshold).astype(int))

    # Trivial baseline: flag the same fraction of test points at random
    # would give precision ~= prevalence; report prevalence for context.
    results = {
        "data": "synthetic transactions with injected anomalies (seed=42)",
        "features": FEATURES,
        "n_total": int(len(data.frame)),
        "anomaly_prevalence": round(float(data.y.mean()), 4),
        "n_train": int(len(train.frame)),
        "n_validation": int(len(val.frame)),
        "n_test": int(len(test.frame)),
        "model": "isolation forest from scratch, 200 trees, subsample 256",
        "threshold_from_validation": round(threshold, 4),
        "test_precision": round(metrics["precision"], 4),
        "test_recall": round(metrics["recall"], 4),
        "test_f1": round(metrics["f1"], 4),
        "test_roc_auc": round(roc_auc(test.y, test_scores), 4),
        "confusion": {k: metrics[k] for k in ("tp", "fp", "fn", "tn")},
        "mean_score_anomalies": round(float(test_scores[test.y == 1].mean()), 4),
        "mean_score_normal": round(float(test_scores[test.y == 0].mean()), 4),
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
