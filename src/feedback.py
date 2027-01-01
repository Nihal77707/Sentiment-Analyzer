"""Save user corrections locally without changing the trained model."""
import csv
from pathlib import Path

from data_loader import LABELS


def save_feedback(path, comment, predicted_label, corrected_label, model_name, recorded_at):
    if predicted_label not in LABELS or corrected_label not in LABELS:
        raise ValueError("Feedback labels must be real model labels.")
    if predicted_label == corrected_label:
        raise ValueError("A correction must differ from the predicted label.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "comment",
                "predicted_label",
                "corrected_label",
                "model",
                "recorded_at",
            ],
        )
        if needs_header:
            writer.writeheader()
        writer.writerow({
            "comment": comment,
            "predicted_label": predicted_label,
            "corrected_label": corrected_label,
            "model": model_name,
            "recorded_at": recorded_at,
        })
