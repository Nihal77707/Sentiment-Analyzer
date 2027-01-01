"""Model 1: character TF-IDF + Logistic Regression."""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from data_loader import ROOT, load_data
from evaluate import evaluate
from features import build_vectorizer
from uncertainty import save_review_report

train, dev, test = load_data()
vectorizer = build_vectorizer()
x_train = vectorizer.fit_transform(train["clean"])     # fitted on training data only
x_dev = vectorizer.transform(dev["clean"])

best_f1 = -1
for c in [0.3, 1, 3]:                                  # choose C using dev data
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=1000)
    model.fit(x_train, train["label"])
    f1 = f1_score(dev["label"], model.predict(x_dev), average="macro")
    print(f"C={c}: dev macro F1 = {f1:.4f}")
    if f1 > best_f1:
        best_f1, best = f1, model

pipeline = Pipeline([("tfidf", vectorizer), ("clf", best)])
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(pipeline, ROOT / "models" / "baseline.joblib", compress=3)

dev_probabilities = pd.DataFrame(pipeline.predict_proba(x_dev), columns=best.classes_)
save_review_report("baseline", dev["label"].tolist(), dev_probabilities)

proba = pipeline.predict_proba(test["clean"])
evaluate("baseline", list(best.classes_), dev["label"], best.predict(x_dev),
         test, best.classes_[proba.argmax(1)], proba.max(1))
