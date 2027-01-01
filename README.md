# CineSentiment: Tamil-English Movie Comment Sentiment Analyzer

## Live Demo

[Tamil movie comment sentiment · Streamlit](https://sentiment-analyzer-5kwj5zmbzrko6rhlisvuql.streamlit.app/)

CineSentiment is a Python and Streamlit application for predicting sentiment in Tamil, English, and Tanglish movie comments. It uses a character n-gram TF-IDF and Logistic Regression baseline, and includes code and a Google Colab notebook for optional MuRIL training.

## Problem statement

Movie comments often combine Tamil script, English, and Tamil written with Latin letters (Tanglish). Spelling variation, mixed scripts, slang, and short informal comments make sentiment classification difficult.

## Objectives

- Predict one of the dataset's sentiment labels for a comment or a CSV column.
- Show class probabilities and a simple word-removal explanation.
- Flag low-confidence predictions for human review using a threshold selected on dev data.
- Compare baseline and MuRIL predictions when both trained models are available.
- Report baseline performance on the official data splits without using the test split to select settings.

## Features

- **Single comment:** displays a predicted label, probabilities, detected script, and the three words with the largest probability changes when removed one at a time.
- **Human review:** marks a prediction **Needs human review** when its maximum class probability is below a dev-selected threshold. The Model information page shows the dev accuracy and coverage curve used to select it.
- **Correction feedback:** lets a user submit a different label and appends the comment, prediction, correction, model, and timestamp to `data/feedback.csv`. Feedback is local, ignored by Git, and does not retrain the model.
- **CSV bulk analysis:** accepts a UTF-8 CSV, lets the user choose a comment column, skips blank comments, and offers downloadable predictions. It also shows the predicted-label share, the most confident Positive and Negative comments, and comments needing review.
- **Dashboard:** summarizes single-comment and CSV predictions made in the current app session.
- **Model comparison:** compares baseline and MuRIL probabilities side by side when both models are available. MuRIL is currently absent, so the page displays a message explaining this.
- **Model information:** shows available evaluation reports, dataset counts, and the review-threshold curve.

The model's labels are exactly `Positive`, `Negative`, `Mixed_feelings`, `unknown_state`, and `not-Tamil`. The dataset has **no Neutral label**. `not-Tamil` is a dataset class, not a sentiment category.

## Technologies

- Python 3.11 or newer
- pandas, scikit-learn, joblib, and Matplotlib
- Streamlit
- pytest
- Optional for MuRIL: PyTorch and Hugging Face Transformers; the notebook is set up for Google Colab with a GPU

## Dataset source, license, and description

The project uses the Tamil sentiment portion of [DravidianCodeMix 2020](https://zenodo.org/records/4750858), by Chakravarthi et al., released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

The official train, dev, and test files contain 44,020 YouTube comments in total. The source files have 35,220 train rows, 4,398 dev rows, and 4,402 test rows. The loader removes empty or invalid-label rows and duplicate, conflicting, or overlapping examples according to the split-protection rules. It processes test first so later training rows cannot remove test examples; the supplied summary reports all 4,402 test rows used and zero empty or invalid-label test rows removed.

### Rows and labels by split

The following counts are copied from `results/reports/data_summary.json`. “Removed” combines the reported empty/invalid-label and duplicate/conflict/leakage counts.

| Split | Rows in source file | Empty/invalid removed | Duplicate/conflict/leakage removed | Rows used |
|---|---:|---:|---:|---:|
| Train | 35,220 | 0 | 483 | 34,737 |
| Dev | 4,398 | 0 | 20 | 4,378 |
| Test | 4,402 | 0 | 0 | 4,402 |

| Label | Train | Dev | Test |
|---|---:|---:|---:|
| `Mixed_feelings` | 3,839 | 511 | 510 |
| `Negative` | 4,133 | 521 | 547 |
| `Positive` | 19,627 | 2,433 | 2,503 |
| `not-Tamil` | 1,667 | 188 | 211 |
| `unknown_state` | 5,471 | 725 | 631 |

### Script counts by split

| Detected script | Train | Dev | Test |
|---|---:|---:|---:|
| English letters | 28,132 | 3,517 | 3,540 |
| Tamil script | 5,031 | 634 | 628 |
| Mixed scripts | 1,520 | 224 | 223 |
| Other | 54 | 3 | 11 |

## System architecture

```text
DravidianCodeMix ZIP
        |
        v
data_loader.py -> clean text and official train/dev/test splits
        |
        +--> character TF-IDF -> Logistic Regression -> baseline.joblib
        |                                             |
        +--> optional MuRIL fine-tuning in Colab      v
                                                predict.py
                                                    |
                                                    v
                                             Streamlit app
```

## Folder structure

```text
.
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/DravidianCodeMix-2020.zip     # downloaded dataset; not tracked by Git
│   └── feedback.csv                      # created only after feedback is submitted; ignored by Git
├── models/
│   ├── baseline.joblib
│   └── muril/                            # optional; not currently present
├── notebooks/
│   └── train_muril_colab.ipynb
├── results/
│   ├── figures/
│   │   └── baseline_confusion.png
│   └── reports/
│       ├── baseline_errors.csv
│       ├── baseline_metrics.json
│       ├── baseline_report.txt
│       ├── baseline_review_threshold.json
│       ├── comparison.md
│       ├── data_summary.json
│       └── error_analysis.md
├── src/
│   ├── bulk_summary.py
│   ├── calibrate.py
│   ├── csv_input.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── features.py
│   ├── feedback.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── train_transformer.py
│   └── uncertainty.py
├── tests/
│   ├── conftest.py
│   ├── test_bulk_summary.py
│   ├── test_csv_input.py
│   ├── test_feedback.py
│   ├── test_model_comparison.py
│   ├── test_predict.py
│   ├── test_preprocessing.py
│   └── test_uncertainty.py
├── requirements.txt
└── README.md
```

## Methodology

1. **Load and split:** `src/data_loader.py` reads the official files from the dataset ZIP. It protects test rows, filters invalid labels and empty text, and removes duplicate, conflicting, or overlapping training examples.
2. **Clean text:** `src/preprocessing.py` normalizes Unicode, unescapes HTML, removes URLs and user mentions, shortens long repeated characters, and normalizes whitespace.
3. **Train the baseline:** `src/features.py` creates character-level TF-IDF features using 2–5 character n-grams, `min_df=3`, at most 80,000 features, and sublinear term frequency. `src/train_baseline.py` fits Logistic Regression with balanced class weights. It selects `C` from `0.3`, `1`, and `3` using dev macro F1; the vectorizer is fitted on training data only.
4. **Select a review threshold:** `src/uncertainty.py` selects the threshold with the highest dev accuracy among thresholds retaining at least 80% dev coverage. Test data is not used for threshold selection. Predictions below the chosen threshold are marked for human review.
5. **Evaluate:** `src/evaluate.py` writes dev/test metrics, a per-class test report, test errors, and a confusion-matrix figure. Test results are for reporting, not model or threshold selection.
6. **Explain a single prediction:** the app removes each whitespace-delimited word in turn and measures the change in the original predicted class's probability. This is a sensitivity explanation, not proof of a word's meaning or causal effect.
7. **Optional MuRIL:** `src/train_transformer.py` fine-tunes a MuRIL sequence classifier; `notebooks/train_muril_colab.ipynb` guides running it in Colab. MuRIL results are shown only after a model and report are added.

## Installation and how to run

Run these commands from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run .\app\streamlit_app.py
```

The first training or calibration run downloads the dataset ZIP to `data/raw/` if it is not already present. To run the tests:

```powershell
python -m pytest -q
```

### Train the baseline

```powershell
python .\src\train_baseline.py
```

This trains and saves `models/baseline.joblib`, chooses settings on dev data, creates a dev-set review-threshold report, and writes evaluation reports and a confusion matrix under `results/`.

### Train MuRIL (optional)

MuRIL is not included in the standard requirements. The notebook uses a GPU runtime in Google Colab:

1. Zip the project as `tamil-english-sentiment-analyzer.zip` and upload it when prompted by `notebooks/train_muril_colab.ipynb`.
2. Select a T4 GPU runtime and run the notebook cells. It installs Transformers and runs `src/train_transformer.py`.
3. Download `muril_results.zip` from the notebook and extract it into the project folder.

The notebook and MuRIL training were not run as part of this README update. No `results/reports/muril_metrics.json` exists, so **MuRIL has not been trained yet** in the saved results.

### Recalibrate a saved model

After the dataset is available, calibrate a model using only the official dev split:

```powershell
python .\src\calibrate.py baseline
```

Use `muril` instead of `baseline` after adding a trained MuRIL model. The command writes `results/reports/<model>_review_threshold.json`.

## Evaluation results

The saved `baseline_metrics.json` contains these overall metrics. Values are copied directly from that report; precision, recall, F1, and accuracy are on a 0–1 scale.

| Metric | Dev | Test |
|---|---:|---:|
| Accuracy | 0.553905893101873 | 0.567014993184916 |
| Macro precision | 0.4597351245761492 | 0.47102701523694773 |
| Macro recall | 0.5304823134702902 | 0.5468035167799035 |
| Macro F1 | 0.4814201322701995 | 0.4955407788439638 |
| Weighted precision | 0.6229485373772307 | 0.6324605787259908 |
| Weighted recall | 0.553905893101873 | 0.567014993184916 |
| Weighted F1 | 0.5753902961974366 | 0.5869224529642272 |

The comparison report selects **baseline** as the best model by dev macro F1. It is the only model with saved evaluation metrics.

### Test metrics by detected script

These values are copied from `baseline_metrics.json`. The `Other` group contains 11 rows.

| Script | Rows | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tamil script | 628 | 0.6353503184713376 | 0.5049007261175403 | 0.520256785216445 | 0.5023324279395612 | 0.7028743718375081 | 0.6353503184713376 | 0.6597843518800558 |
| English letters | 3,540 | 0.5562146892655367 | 0.46310124452773477 | 0.5394353025028751 | 0.4870279304139024 | 0.6219079141786492 | 0.5562146892655367 | 0.5749863246724489 |
| Mixed scripts | 223 | 0.5246636771300448 | 0.47560175164341834 | 0.4842894560636496 | 0.46682234838685177 | 0.5931987862107443 | 0.5246636771300448 | 0.5453797846070365 |
| Other | 11 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

### Test metrics by label

| Label | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `Mixed_feelings` | 0.257 | 0.335 | 0.291 | 510 |
| `Negative` | 0.407 | 0.516 | 0.455 | 547 |
| `Positive` | 0.833 | 0.622 | 0.712 | 2,503 |
| `not-Tamil` | 0.466 | 0.739 | 0.571 | 211 |
| `unknown_state` | 0.393 | 0.521 | 0.448 | 631 |
| Accuracy | — | — | 0.567 | 4,402 |
| Macro average | 0.471 | 0.547 | 0.496 | 4,402 |
| Weighted average | 0.632 | 0.567 | 0.587 | 4,402 |

The test confusion matrix is available at [`results/figures/baseline_confusion.png`](results/figures/baseline_confusion.png).

### Dev-set review threshold

The saved threshold report selects **0.4190772087979412** using the rule “highest dev accuracy with at least 80% dev coverage.” At this threshold, dev accuracy changes from **0.5543156456388066** with **1.0** coverage to **0.6060347281525762** with **0.8000455477112275** coverage. These are calibration-report values; the overall dev metrics above come from `baseline_metrics.json`.

| Threshold | Dev accuracy among covered comments | Dev coverage |
|---:|---:|---:|
| 0.0 | 0.5543156456388066 | 1.0 |
| 0.1 | 0.5543156456388066 | 1.0 |
| 0.2 | 0.5543156456388066 | 1.0 |
| 0.3 | 0.5581931320580779 | 0.9881575950808472 |
| 0.4 | 0.5942422596414992 | 0.8385333636984742 |
| 0.4190772087979412 | 0.6060347281525762 | 0.8000455477112275 |
| 0.5 | 0.6632653061224489 | 0.6249145980414484 |
| 0.6 | 0.7307094769549456 | 0.43976315190161697 |
| 0.7 | 0.801354401805869 | 0.3026645411068094 |
| 0.8 | 0.870722433460076 | 0.17968572079253017 |
| 0.9 | 0.9318181818181818 | 0.08016397176041903 |

## Error analysis

`results/reports/error_analysis.md` reports **1,906 wrong predictions out of 4,402 test comments**. The most frequent error pairs listed there are:

| Actual label | Predicted label | Count |
|---|---|---:|
| `Positive` | `unknown_state` | 325 |
| `Positive` | `Mixed_feelings` | 287 |
| `Positive` | `Negative` | 225 |
| `Mixed_feelings` | `Positive` | 123 |
| `Positive` | `not-Tamil` | 108 |

The report suggests that mixed opinions, unclear opinions, class weighting, sarcasm, slang, and Tanglish spelling variation may contribute. These are interpretations in the report, not experimentally verified causes. It also notes that `not-Tamil` is a language label and that some annotation noise may be present. Individual misclassified comments are in `results/reports/baseline_errors.csv`.

## Screenshots

No Streamlit application screenshots are currently present. Capture these screens and save them under `results/figures/`:

- `single-comment.png` — prediction, script badge, word explanation, and review status.
- `csv-bulk-analysis.png` — label shares, confidence leaders, and review list.
- `model-information.png` — evaluation and dev threshold curve.
- `model-comparison.png` — the missing-MuRIL message now, or side-by-side predictions after MuRIL is available.
- `dashboard.png` — the session prediction summary.

## Limitations

- Baseline macro F1 is 0.4955407788439638 on the test set, and `Mixed_feelings` has a test F1-score of 0.291.
- Tanglish has no standard spelling. Dialects, sarcasm, slang, and new spellings can lead to errors.
- A probability is model confidence, not a guarantee of correctness. The word-removal explanation measures sensitivity and does not establish meaning or causation.
- `unknown_state` and `not-Tamil` are dataset labels; they are not conventional sentiment categories.
- The displayed metrics describe the supplied data and should not be assumed to generalize to newer comments.
- MuRIL results are unavailable until the optional model has been trained and its files added.

## Future enhancements

- Train and evaluate MuRIL, then compare its saved test results with the baseline.
- Evaluate probability calibration and review thresholds on additional held-out data.
- Improve handling of sarcasm, dialects, spelling variation, and mixed opinions.
- Collect newer comments and evaluate whether performance changes over time.
