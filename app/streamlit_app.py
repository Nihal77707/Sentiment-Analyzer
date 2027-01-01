import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from predict import available_models, explain_prediction, load_predictor  # noqa: E402
from feedback import save_feedback  # noqa: E402
from bulk_summary import summarize_bulk  # noqa: E402
from preprocessing import clean_text, script_of  # noqa: E402

NAMES = {"Positive": "Positive", "Negative": "Negative", "Mixed_feelings": "Mixed feelings",
         "unknown_state": "Unknown state", "not-Tamil": "Not Tamil"}
REPORTS = ROOT / "results" / "reports"

st.set_page_config(page_title="Tamil movie comment sentiment", page_icon="🎬", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Mukta+Malar:wght@400;600;800&display=swap');
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) {font-family:'Mukta Malar',sans-serif}
.banner {background:#4a1942;color:#fff;padding:1.4rem 1.8rem;border-radius:4px;
         border-bottom:8px dotted #f2a900;margin-bottom:1rem}
.banner h1 {color:#fff;margin:0;padding:0;font-weight:800}
</style><div class="banner"><h1>Movie comment sentiment</h1>
Tamil, English and Tanglish comments · தமிழ் திரைப்படக் கருத்துகள்</div>""",
            unsafe_allow_html=True)

models = available_models()
if not models:
    st.error("No model found. Run: python src/train_baseline.py")
    st.stop()
model_name = st.sidebar.selectbox("Model", models)
page = st.sidebar.radio("Page", ["Single comment", "CSV bulk analysis",
                                 "Dashboard", "Model information", "Model comparison"])
get_model = st.cache_resource(load_predictor)        # load each model only once
st.session_state.setdefault("history", [])           # predictions made in this session


@st.cache_data
def load_review_report(name):
    path = REPORTS / f"{name}_review_threshold.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


review_report = load_review_report(model_name)


def analyse(texts, predictor=None):
    predictor = predictor or get_model(model_name)
    proba = predictor(texts)
    confidence = proba.max(axis=1)
    predicted_labels = proba.idxmax(axis=1)
    result = pd.DataFrame({"comment": texts,
                           "predicted_label": predicted_labels,
                           "sentiment": predicted_labels.map(NAMES),
                           "confidence_%": (confidence * 100).round(1),
                           "needs_review": confidence < review_report["threshold"]
                           if review_report else None})
    for label in proba.columns:
        result[f"{NAMES[label]} %"] = (proba[label] * 100).round(1)
    return result


if page == "Single comment":
    text = st.text_area("Comment", placeholder="Padam semma mass! / படம் அருமை", max_chars=2000)
    if st.button("Analyse comment", type="primary"):
        if not clean_text(text):
            st.warning("Type a comment first.")
        else:
            predictor = get_model(model_name)
            row = analyse([text], predictor)
            st.session_state.history += row[["sentiment"]].to_dict("records")
            st.text(text)
            script = html.escape(script_of(text))
            st.markdown(
                f'<span style="display:inline-block;padding:0.2rem 0.65rem;'
                f'border-radius:999px;background:#f3e5f0;color:#4a1942">'
                f'Script: {script}</span>',
                unsafe_allow_html=True,
            )
            a, b = st.columns(2)
            a.metric("Predicted sentiment", row["sentiment"][0])
            b.metric("Confidence", f"{row['confidence_%'][0]}%")
            if review_report:
                if row["needs_review"][0]:
                    st.warning("Needs human review: confidence is below the dev-set threshold.")
                else:
                    st.success("Confidence meets the dev-set review threshold.")
            else:
                st.info("Needs human review status is unavailable: calibrate this model on dev data.")
            chart = row[[c for c in row if c.endswith(" %")]].T
            chart.columns = ["Probability %"]
            st.bar_chart(chart, horizontal=True, color="#8a2e6b")
            explanation = explain_prediction(text, predictor)
            strongest = sorted(
                explanation["word_effects"],
                key=lambda item: abs(item["change_pp"]),
                reverse=True,
            )[:3]
            if strongest:
                highlighted = []
                position = 0
                for effect in sorted(strongest, key=lambda item: item["start"]):
                    highlighted.append(html.escape(text[position:effect["start"]]))
                    color = "#b8e0c2" if effect["change_pp"] >= 0 else "#f4c7a1"
                    tooltip = f"Probability change when removed: {effect['change_pp']:+.1f} pp"
                    highlighted.append(
                        f'<mark title="{tooltip}" style="background:{color}">'
                        f'{html.escape(effect["word"])}</mark>'
                    )
                    position = effect["end"]
                highlighted.append(html.escape(text[position:]))
                st.markdown("**Most influential words**  \n" + "".join(highlighted),
                            unsafe_allow_html=True)
                impacts = pd.DataFrame([
                    {"Word": effect["word"],
                     "Predicted-class probability change when removed (pp)":
                         round(effect["change_pp"], 1)}
                    for effect in strongest
                ])
                st.dataframe(impacts, hide_index=True)
            else:
                st.info("No words to explain.")
            st.caption("Confidence is the model's probability, not a guarantee of correctness.")
            with st.form("correction_form"):
                st.caption("Corrections are saved locally and do not retrain the model.")
                corrected_label = st.selectbox(
                    "Correct label",
                    list(NAMES),
                    format_func=lambda label: NAMES[label],
                )
                if st.form_submit_button("Save correction"):
                    predicted_label = row["predicted_label"][0]
                    if corrected_label == predicted_label:
                        st.warning("Choose a different label to record a correction.")
                    else:
                        save_feedback(
                            ROOT / "data" / "feedback.csv",
                            text,
                            predicted_label,
                            corrected_label,
                            model_name,
                            datetime.now(timezone.utc).isoformat(),
                        )
                        st.success("Correction saved. The model was not retrained.")

elif page == "CSV bulk analysis":
    file = st.file_uploader("Upload a UTF-8 CSV", type="csv")
    if file:
        try:
            data = pd.read_csv(file, encoding="utf-8-sig")
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            st.error("Could not read this file. Save it as 'CSV UTF-8' and upload again.")
            st.stop()
        column = st.selectbox("Comment column", data.columns)
        if st.button("Analyse all comments", type="primary"):
            texts = [t for t in data[column].dropna().astype(str) if clean_text(t)]
            if not texts:
                st.warning("That column has no text.")
            else:
                result = analyse(texts)
                st.session_state.history += result[["sentiment"]].to_dict("records")
                st.session_state.bulk = result
                st.info(f"{len(texts)} analysed, {len(data) - len(texts)} empty rows skipped.")
        if "bulk" in st.session_state:
            bulk = st.session_state.bulk
            st.dataframe(bulk, hide_index=True)
            st.download_button("Download results",
                               bulk.to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv")
            summary = summarize_bulk(bulk)
            st.subheader("Sentiment share")
            share = summary["sentiment_share"].rename(index=NAMES).mul(100).round(1)
            st.bar_chart(share, color="#8a2e6b")
            st.dataframe(
                pd.DataFrame({"Sentiment": share.index, "Share (%)": share.values}),
                hide_index=True,
            )

            st.subheader("Most confident positive and negative comments")
            positive_col, negative_col = st.columns(2)
            for column, label in ((positive_col, "Positive"), (negative_col, "Negative")):
                if label in summary["most_confident"]:
                    item = summary["most_confident"][label]
                    column.metric("Highest confidence", f"{item['confidence_%']}%")
                    column.text(item["comment"])
                else:
                    column.info(f"No {label.lower()} predictions in this file.")

            st.subheader("Comments needing review")
            if review_report:
                reviews = summary["needs_review"]
                if reviews.empty:
                    st.success("No comments in this file need human review.")
                else:
                    st.dataframe(
                        reviews[["comment", "sentiment", "confidence_%"]],
                        hide_index=True,
                    )
            else:
                st.info("Review flags are unavailable until this model is calibrated on dev data.")

elif page == "Dashboard":
    labels = [NAMES[c] for c in get_model(model_name)(["ok"]).columns]
    counts = pd.Series([h["sentiment"] for h in st.session_state.history],
                       dtype=str).value_counts().reindex(labels, fill_value=0)
    st.metric("Comments analysed", int(counts.sum()))
    for col, label in zip(st.columns(len(labels)), labels):
        col.metric(label, int(counts[label]))
    if counts.sum():
        st.bar_chart(counts, color="#8a2e6b")
    else:
        st.info("Analyse a comment or a CSV to fill this dashboard.")

elif page == "Model comparison":
    st.subheader("Baseline vs MuRIL")
    if "muril" not in models:
        st.info("MuRIL model not found at models/muril. Add a trained MuRIL model to compare.")
    elif "baseline" not in models:
        st.warning("Both baseline and MuRIL models are required for a side-by-side comparison.")
    else:
        text = st.text_area(
            "Comment to compare",
            placeholder="Padam semma mass! / படம் அருமை",
            max_chars=2000,
        )
        if st.button("Compare models", type="primary"):
            if not clean_text(text):
                st.warning("Type a comment first.")
            else:
                baseline = get_model("baseline")([text]).iloc[0]
                muril = get_model("muril")([text]).iloc[0]
                left, right = st.columns(2)
                for column, name, probabilities in (
                    (left, "Baseline", baseline),
                    (right, "MuRIL", muril),
                ):
                    label = probabilities.idxmax()
                    column.subheader(name)
                    column.metric("Predicted sentiment", NAMES[label])
                    column.metric("Confidence", f"{probabilities.max() * 100:.1f}%")
                    table = probabilities.rename(index=NAMES).to_frame("Probability")
                    column.dataframe(table, hide_index=False)

else:
    st.subheader(f"Selected model: {model_name}")
    path = REPORTS / f"{model_name}_metrics.json"
    if path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame({"dev": m["dev"], "test": m["test"]}).round(3))
        st.write("Test results by script")
        st.dataframe(pd.DataFrame(m["test_by_script"]).T.round(3))
        st.text((REPORTS / f"{model_name}_report.txt").read_text(encoding="utf-8"))
        st.image(str(ROOT / "results" / "figures" / f"{model_name}_confusion.png"), width=600)
    st.subheader("Human-review threshold")
    if review_report:
        st.write(
            f"Selected on the dev set: **{review_report['threshold']:.3f}**. "
            f"Dev accuracy changed from "
            f"{review_report['dev_accuracy_before']:.1%} to "
            f"{review_report['dev_accuracy_after']:.1%}; "
            f"coverage is {review_report['dev_coverage']:.1%}."
        )
        curve = pd.DataFrame(review_report["curve"]).set_index("threshold")
        st.line_chart(curve[["accuracy", "coverage"]])
        st.dataframe(curve, hide_index=False)
        st.caption(review_report["selection_rule"])
    else:
        st.info("No dev-set review threshold is available. Run python src/calibrate.py "
                f"{model_name} to calibrate this model.")
    st.subheader("Dataset")
    st.write("DravidianCodeMix, Tamil sentiment files (YouTube comments, CC BY 4.0).")
    st.json(json.loads((REPORTS / "data_summary.json").read_text(encoding="utf-8")))
    st.subheader("Method")
    st.write("Clean text, remove duplicates and leakage, train on the official train file, "
             "tune on dev, report on test. Sarcasm, dialects and new Tanglish spellings "
             "can cause wrong predictions.")
