import pandas as pd
import pytest

from uncertainty import build_review_report


def test_threshold_improves_accuracy_while_retaining_minimum_dev_coverage():
    probabilities = pd.DataFrame(
        [
            [0.9, 0.1],
            [0.1, 0.8],
            [0.7, 0.3],
            [0.4, 0.6],
            [0.5, 0.5],
        ],
        columns=["Positive", "Negative"],
    )

    report = build_review_report(
        "baseline",
        ["Positive", "Negative", "Positive", "Negative", "Negative"],
        probabilities,
    )

    assert report["data_split"] == "dev"
    assert report["threshold"] == pytest.approx(0.6)
    assert report["dev_accuracy_before"] == pytest.approx(0.8)
    assert report["dev_accuracy_after"] == pytest.approx(1.0)
    assert report["dev_coverage"] == pytest.approx(0.8)


def test_threshold_requires_non_empty_matching_dev_rows():
    with pytest.raises(ValueError, match="same non-zero length"):
        build_review_report("baseline", [], pd.DataFrame(columns=["Positive"]))
