import pandas as pd
import pytest

from bulk_summary import summarize_bulk


def test_bulk_summary_reports_share_top_confidence_and_review_rows():
    result = pd.DataFrame(
        {
            "comment": ["positive low", "positive high", "negative", "mixed"],
            "predicted_label": ["Positive", "Positive", "Negative", "Mixed_feelings"],
            "sentiment": ["Positive", "Positive", "Negative", "Mixed feelings"],
            "confidence_%": [55.0, 92.0, 88.0, 70.0],
            "needs_review": [True, False, False, False],
        }
    )

    summary = summarize_bulk(result)

    assert summary["sentiment_share"]["Positive"] == pytest.approx(0.5)
    assert summary["most_confident"]["Positive"]["comment"] == "positive high"
    assert summary["most_confident"]["Negative"]["comment"] == "negative"
    assert summary["needs_review"]["comment"].tolist() == ["positive low"]
