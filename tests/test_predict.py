import pandas as pd
import pytest

from predict import explain_prediction


def keyword_predictor(texts):
    rows = []
    for text in texts:
        positive = 0.8 if "great" in text else 0.6
        rows.append({"Positive": positive, "Negative": 1 - positive})
    return pd.DataFrame(rows)


def test_explanation_measures_probability_change_for_each_word():
    explanation = explain_prediction("great movie", keyword_predictor)

    assert explanation["label"] == "Positive"
    assert [effect["word"] for effect in explanation["word_effects"]] == [
        "great", "movie"
    ]
    assert explanation["word_effects"][0]["change_pp"] == pytest.approx(20)
    assert explanation["word_effects"][1]["change_pp"] == 0


def test_explanation_handles_a_single_word():
    explanation = explain_prediction("அருமை", keyword_predictor)

    assert explanation["label"] == "Positive"
    assert len(explanation["word_effects"]) == 1
    assert explanation["word_effects"][0]["word"] == "அருமை"
