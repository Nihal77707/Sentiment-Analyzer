"""Choose and report a confidence threshold using dev-set predictions only."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "results" / "reports"
MINIMUM_COVERAGE = 0.8


def _metrics_at_threshold(correct, confidence, threshold):
    covered = confidence >= threshold
    coverage = float(covered.mean())
    accuracy = float(correct[covered].mean()) if covered.any() else 0.0
    return {"threshold": float(threshold), "accuracy": accuracy, "coverage": coverage}


def build_review_report(model_name, dev_labels, dev_probabilities):
    """Select the most accurate threshold that retains at least 80% of dev rows."""
    if len(dev_labels) == 0 or len(dev_probabilities) != len(dev_labels):
        raise ValueError("Dev labels and probabilities must have the same non-zero length.")
    if dev_probabilities.empty:
        raise ValueError("Dev probabilities must include at least one model label.")

    labels = np.asarray(dev_probabilities.columns)
    probabilities = dev_probabilities.to_numpy()
    predictions = labels[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predictions == np.asarray(dev_labels)

    candidates = sorted({0.0, *(float(value) for value in confidence)})
    eligible = [
        _metrics_at_threshold(correct, confidence, threshold)
        for threshold in candidates
        if (confidence >= threshold).mean() >= MINIMUM_COVERAGE
    ]
    selected = max(
        eligible,
        key=lambda row: (row["accuracy"], row["coverage"], -row["threshold"]),
    )
    curve_thresholds = sorted({*(step / 10 for step in range(10)), selected["threshold"]})
    curve = [
        _metrics_at_threshold(correct, confidence, threshold)
        for threshold in curve_thresholds
    ]
    baseline = _metrics_at_threshold(correct, confidence, 0.0)

    return {
        "model": model_name,
        "data_split": "dev",
        "minimum_coverage": MINIMUM_COVERAGE,
        "selection_rule": "Highest dev accuracy with at least 80% dev coverage.",
        "threshold": selected["threshold"],
        "dev_accuracy_before": baseline["accuracy"],
        "dev_accuracy_after": selected["accuracy"],
        "dev_coverage": selected["coverage"],
        "curve": curve,
    }


def save_review_report(model_name, dev_labels, dev_probabilities):
    report = build_review_report(model_name, dev_labels, dev_probabilities)
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{model_name}_review_threshold.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
