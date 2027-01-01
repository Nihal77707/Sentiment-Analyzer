"""Model 2: fine-tune MuRIL. Run on a GPU (Google Colab)."""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_loader import LABELS, ROOT, load_data
from evaluate import evaluate
from uncertainty import save_review_report

p = argparse.ArgumentParser()
p.add_argument("--model", default="google/muril-base-cased")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--limit", type=int, default=0, help="small number for a quick code test")
args = p.parse_args()

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
train, dev, test = load_data()
if args.limit:
    train, dev, test = [d.head(args.limit) for d in (train, dev, test)]

tokenizer = AutoTokenizer.from_pretrained(args.model)   # text -> token numbers
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)


def batches(df, shuffle=False):
    def collate(rows):
        texts, labels = zip(*rows)
        enc = tokenizer(list(texts), truncation=True, max_length=128,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([LABELS.index(l) for l in labels])
        return enc
    return DataLoader(list(zip(df["clean"], df["label"])), batch_size=32,
                      shuffle=shuffle, collate_fn=collate)


def predict(df):
    model.eval()
    out = []
    with torch.no_grad():
        for b in batches(df):
            b.pop("labels")
            out.append(model(**b.to(device)).logits.softmax(-1).cpu().numpy())
    proba = np.concatenate(out)
    return np.array(LABELS)[proba.argmax(1)], proba.max(1), proba


# class weights make rare labels count more
present = np.unique(train["label"])
weights = dict(zip(present, compute_class_weight("balanced", classes=present, y=train["label"])))
loss_fn = torch.nn.CrossEntropyLoss(
    weight=torch.tensor([weights.get(l, 1.0) for l in LABELS], dtype=torch.float).to(device))
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
loader = batches(train, shuffle=True)

best_f1, save_to = -1, ROOT / "models" / "muril"
for epoch in range(args.epochs):
    model.train()
    total = 0
    for b in loader:
        b = b.to(device)
        labels = b.pop("labels")
        loss = loss_fn(model(**b).logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    f1 = f1_score(dev["label"], predict(dev)[0], average="macro")
    print(f"epoch {epoch + 1}: loss={total / len(loader):.4f} dev macro F1={f1:.4f}")
    if f1 > best_f1:                                    # keep the best epoch
        best_f1 = f1
        model.save_pretrained(save_to)
        tokenizer.save_pretrained(save_to)

model = AutoModelForSequenceClassification.from_pretrained(save_to).to(device)
test_pred, confidence, _ = predict(test)
dev_predictions = predict(dev)[2]
dev_probabilities = pd.DataFrame(dev_predictions, columns=LABELS)
save_review_report("muril", dev["label"].tolist(), dev_probabilities)
evaluate("muril", LABELS, dev["label"],
         np.array(LABELS)[dev_predictions.argmax(1)], test, test_pred, confidence)
