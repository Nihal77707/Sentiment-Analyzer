"""Summaries for comments analyzed in a CSV upload."""
from data_loader import LABELS


def summarize_bulk(result):
    sentiment_share = (
        result["predicted_label"].value_counts(normalize=True).reindex(LABELS, fill_value=0)
    )
    most_confident = {}
    for label in ("Positive", "Negative"):
        candidates = result[result["predicted_label"] == label]
        if not candidates.empty:
            most_confident[label] = candidates.loc[candidates["confidence_%"].idxmax()]

    needs_review = result[result["needs_review"].eq(True)]
    return {
        "sentiment_share": sentiment_share,
        "most_confident": most_confident,
        "needs_review": needs_review,
    }
