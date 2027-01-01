"""Load a saved model and predict sentiment probabilities."""
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import clean_text

MODELS = Path(__file__).resolve().parent.parent / "models"


def explain_prediction(text, predictor):
    """Measure each token's effect on the original predicted class probability."""
    probabilities = predictor([text])
    predicted_label = probabilities.iloc[0].idxmax()
    original_probability = float(probabilities.iloc[0][predicted_label])
    effects = []

    for match in re.finditer(r"\S+", text):
        without_word = text[:match.start()] + text[match.end():]
        changed_probability = float(predictor([without_word]).iloc[0][predicted_label])
        effects.append({
            "word": match.group(),
            "start": match.start(),
            "end": match.end(),
            "change_pp": (original_probability - changed_probability) * 100,
        })

    return {
        "label": predicted_label,
        "confidence": original_probability,
        "word_effects": effects,
    }


def available_models():
    found = []
    if (MODELS / "baseline.joblib").exists():
        found.append("baseline")
    if (MODELS / "muril" / "config.json").exists():
        found.append("muril")
    return found


def load_predictor(name):
    """Return a function: list of comments -> table of probabilities (one column per label)."""
    if name == "baseline":
        pipe = joblib.load(MODELS / "baseline.joblib")   # only load files you trust
        return lambda texts: pd.DataFrame(
            pipe.predict_proba([clean_text(t) for t in texts]), columns=pipe.classes_)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODELS / "muril")
    model = AutoModelForSequenceClassification.from_pretrained(MODELS / "muril").eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    def run(texts):
        rows = []
        for i in range(0, len(texts), 32):
            enc = tokenizer([clean_text(t) for t in texts[i:i + 32]], truncation=True,
                            max_length=128, padding=True, return_tensors="pt")
            with torch.no_grad():
                rows += model(**enc).logits.softmax(-1).tolist()
        return pd.DataFrame(rows, columns=labels)
    return run


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "padam semma mass"
    print(load_predictor(available_models()[0])([text]).round(3).T)
