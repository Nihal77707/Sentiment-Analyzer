import csv

import pytest

from feedback import save_feedback


def test_feedback_appends_utf8_rows_with_a_single_header(tmp_path):
    path = tmp_path / "feedback.csv"
    save_feedback(path, "படம் அருமை", "Negative", "Positive", "baseline", "time-1")
    save_feedback(path, "nice movie", "Negative", "Mixed_feelings", "baseline", "time-2")

    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    assert len(rows) == 2
    assert rows[0]["comment"] == "படம் அருமை"
    assert rows[1]["corrected_label"] == "Mixed_feelings"


def test_feedback_rejects_unknown_or_unchanged_labels(tmp_path):
    with pytest.raises(ValueError, match="real model labels"):
        save_feedback(tmp_path / "feedback.csv", "text", "unexpected_label", "Positive",
                      "baseline", "time")
    with pytest.raises(ValueError, match="differ"):
        save_feedback(tmp_path / "feedback.csv", "text", "Positive", "Positive",
                      "baseline", "time")
