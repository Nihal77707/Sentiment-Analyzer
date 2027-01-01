"""Download, read, clean and split the Tamil sentiment files."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from preprocessing import clean_text, script_of

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "data" / "raw" / "DravidianCodeMix-2020.zip"
URL = "https://zenodo.org/records/4750858/files/DravidianCodeMix-2020.zip?download=1"
MD5 = "7850be52919a387f5b36c7a09b05ad87"
LABELS = ["Mixed_feelings", "Negative", "Positive", "not-Tamil", "unknown_state"]


def download():
    if not ZIP_PATH.exists():
        print("Downloading dataset from Zenodo...")
        ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, ZIP_PATH)
    if hashlib.md5(ZIP_PATH.read_bytes()).hexdigest() != MD5:
        raise ValueError("Zip is damaged or different. Delete it and download again.")


def read_split(split):
    """The official files use two formats: train is 'text<TAB>label', dev/test are 'text;label;'."""
    with zipfile.ZipFile(ZIP_PATH) as z:
        raw = z.read(f"DravidianCodeMix/tamil_sentiment_full_{split}.csv").decode("utf-8-sig")
    rows = []
    for line in filter(str.strip, raw.split("\n")):
        if split == "train":
            # A few lines have extra tabs inside the comment; the label is always last.
            *parts, label = [p for p in line.strip().split("\t") if p.strip()]
            text = " ".join(parts)
        else:
            text, label = line.strip().rstrip(";").rsplit(";", 1)
        rows.append((text.strip(), label.strip()))
    return pd.DataFrame(rows, columns=["text", "label"])


def load_data():
    """Return cleaned train, dev and test tables with no text shared between them."""
    download()
    splits, summary, seen = {}, {}, set()
    for name in ["test", "dev", "train"]:          # test is protected first
        df = read_split(name)
        stats = {"rows_in_file": len(df)}
        df["clean"] = df["text"].map(clean_text)
        df = df[(df["clean"] != "") & df["label"].isin(LABELS)]
        stats["empty_or_bad_label_removed"] = stats["rows_in_file"] - len(df)
        if name != "test":                         # the test set stays as released
            before = len(df)
            labels_per_text = df.groupby("clean")["label"].transform("nunique")
            df = df[labels_per_text == 1].drop_duplicates("clean")
            df = df[~df["clean"].isin(seen)]
            stats["duplicate_conflict_or_leak_removed"] = before - len(df)
        seen |= set(df["clean"])
        stats["rows_used"] = len(df)
        stats["labels"] = df["label"].value_counts().to_dict()
        stats["scripts"] = df["text"].map(script_of).value_counts().to_dict()
        splits[name], summary[name] = df.reset_index(drop=True), stats
    out = ROOT / "results" / "reports" / "data_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return splits["train"], splits["dev"], splits["test"]


if __name__ == "__main__":
    load_data()
    print((ROOT / "results/reports/data_summary.json").read_text())
