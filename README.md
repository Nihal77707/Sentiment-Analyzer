# Tamil-English Movie Comment Sentiment Analyzer

## Problem statement
Movie comments mix Tamil, English and Tanglish, so English-only sentiment tools work poorly on them.

## Objectives
Predict the sentiment of one comment or a CSV of comments, show probabilities, and compare a traditional model with a transformer.

## Technologies
Python, pandas, scikit-learn, Matplotlib, Streamlit, PyTorch and Hugging Face Transformers (MuRIL).

## Dataset
[DravidianCodeMix](https://zenodo.org/records/4750858) by Chakravarthi et al., CC BY 4.0. Tamil sentiment train/dev/test files (44,020 comments from YouTube).
Columns are unnamed: comment and label. Labels: `Positive`, `Negative`, `Mixed_feelings`, `unknown_state`, `not-Tamil`. **There is no Neutral label.**
Counts per split and per script are in `results/reports/data_summary.json`.

## Architecture and method
    zip -> data_loader -> preprocessing -> TF-IDF + Logistic Regression -> models/ -> predict -> Streamlit
                                        -> MuRIL fine-tuning (Colab)    ->
Official splits are used. Duplicates, conflicting labels and text shared with dev/test are removed from training. The vectorizer is fitted on training data only. Class weights handle imbalance. Settings are chosen on dev; test is for reporting.

**Traditional vs transformer:** TF-IDF counts character pieces and is fast on a CPU, but ignores wider meaning. MuRIL is pretrained on Indian languages (including transliterated text) and reads words in context, but needs a GPU and more memory. Which scores higher here must be measured.

## App features
- Single comments show the detected script and the words whose removal changes the predicted-class probability the most. This is a model sensitivity explanation, not proof of why a comment has its meaning.
- Low-confidence predictions are marked **Needs human review**. The threshold is selected from dev predictions by maximizing dev accuracy while retaining at least 80% dev coverage; test data is not used for this choice.
- The current baseline threshold is in `results/reports/baseline_review_threshold.json`. On the dev split, accuracy changes from 0.554 to 0.606 at 0.800 coverage. Recalibrate any available model with `python src/calibrate.py baseline` or `python src/calibrate.py muril`.
- Optional corrections are appended to `data/feedback.csv`. They are local, ignored by Git, and never trigger automatic retraining.
- The Model comparison page compares baseline and MuRIL predictions when both models are available. If MuRIL is missing, the page explains that.
- CSV analysis includes label shares, the most confident positive and negative comments, and comments marked for human review.

The only sentiment labels are `Positive`, `Negative`, `Mixed_feelings`, `unknown_state`, and `not-Tamil`. There is no Neutral label.

## Install and run (Python 3.11 or newer, in the project folder)
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

## Tests
    python -m pytest -q

## Train
    python src/train_baseline.py
For MuRIL, upload this project's zip into `notebooks/train_muril_colab.ipynb` on Google Colab. Then extract `muril_results.zip` into the project folder, and `pip install torch transformers`.

## Results (baseline only; MuRIL appears after you train it)
| Model | Dev macro F1 | Test accuracy | Test macro_precision | Test macro_recall | Test macro_f1 | Test weighted_precision | Test weighted_recall | Test weighted_f1 |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.481 | 0.567 | 0.471 | 0.547 | 0.496 | 0.632 | 0.567 | 0.587 |

Best model (highest dev macro F1): **baseline**

```
                precision    recall  f1-score   support

Mixed_feelings      0.257     0.335     0.291       510
      Negative      0.407     0.516     0.455       547
      Positive      0.833     0.622     0.712      2503
     not-Tamil      0.466     0.739     0.571       211
 unknown_state      0.393     0.521     0.448       631

      accuracy                          0.567      4402
     macro avg      0.471     0.547     0.496      4402
  weighted avg      0.632     0.567     0.587      4402
```
![Confusion matrix](results/figures/baseline_confusion.png)

See `results/reports/error_analysis.md`.

## Screenshots
Add your own after running the app: save them in `results/figures/`.

## Limitations
- Macro F1 is modest; `Mixed_feelings` is especially weak.
- Tanglish has no standard spelling, and not every Tamil dialect or sarcasm is understood.
- Confidence is a model probability, not a guarantee of correctness.
- `not-Tamil` and `unknown_state` are dataset labels, not true sentiments.

## Future enhancements
Compare XLM-RoBERTa, calibrate probabilities, and add newer comments.
