"""Calibrate an existing model's review threshold on the official dev split."""
import sys

from data_loader import LABELS, download, read_split
from predict import available_models, load_predictor
from preprocessing import clean_text
from uncertainty import save_review_report


def calibrate(model_name):
    if model_name not in available_models():
        raise ValueError(f"Model is not available: {model_name}")

    download()
    dev = read_split("dev")
    dev["clean"] = dev["text"].map(clean_text)
    dev = dev[(dev["clean"] != "") & dev["label"].isin(LABELS)]
    consistent = dev.groupby("clean")["label"].transform("nunique") == 1
    dev = dev[consistent].drop_duplicates("clean").reset_index(drop=True)
    probabilities = load_predictor(model_name)(dev["clean"].tolist())
    return save_review_report(model_name, dev["label"].tolist(), probabilities)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/calibrate.py <model-name>")
    report_path = calibrate(sys.argv[1])
    print(f"Dev-set review calibration saved to {report_path}")
