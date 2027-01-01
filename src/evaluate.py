"""Metrics, confusion matrix, error analysis and model comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)

from preprocessing import script_of

ROOT = Path(__file__).resolve().parent.parent
REPORTS, FIGURES = ROOT / "results" / "reports", ROOT / "results" / "figures"


def scores(true, pred):
    out = {"accuracy": accuracy_score(true, pred)}
    for avg in ["macro", "weighted"]:
        p, r, f, _ = precision_recall_fscore_support(true, pred, average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    return out


def evaluate(name, labels, dev_true, dev_pred, test_df, test_pred, confidence):
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    true = test_df["label"]
    by_script = test_df["text"].map(script_of)
    result = {"model": name, "dev": scores(dev_true, dev_pred), "test": scores(true, test_pred),
              "test_by_script": {
                  s: {"rows": int((by_script == s).sum()),
                      **scores(true[by_script == s], test_pred[by_script == s])}
                  for s in by_script.unique()}}
    (REPORTS / f"{name}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = classification_report(true, test_pred, labels=labels, zero_division=0, digits=3)
    (REPORTS / f"{name}_report.txt").write_text(report, encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(true, test_pred, labels=labels,
                                            xticks_rotation=35, cmap="Purples", colorbar=False)
    plt.title(f"{name}: test set")
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}_confusion.png", dpi=150)
    plt.close()

    errors = pd.DataFrame({"text": test_df["text"], "actual": true, "predicted": test_pred,
                           "confidence": confidence.round(3), "script": by_script})
    errors = errors[errors["actual"] != errors["predicted"]].sort_values("confidence",
                                                                         ascending=False)
    errors.to_csv(REPORTS / f"{name}_errors.csv", index=False, encoding="utf-8-sig")
    print(report)
    compare()


def compare():
    """Table of all trained models. The best one is chosen on dev data, never on test."""
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(REPORTS.glob("*_metrics.json"))]
    keys = list(results[0]["test"])
    lines = ["| Model | Dev macro F1 | " + " | ".join(f"Test {k}" for k in keys) + " |",
             "|" + "---|" * (len(keys) + 2)]
    for r in results:
        lines.append(f"| {r['model']} | {r['dev']['macro_f1']:.3f} | "
                     + " | ".join(f"{r['test'][k]:.3f}" for k in keys) + " |")
    best = max(results, key=lambda r: r["dev"]["macro_f1"])["model"]
    lines.append(f"\nBest model (highest dev macro F1): **{best}**")
    (REPORTS / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
