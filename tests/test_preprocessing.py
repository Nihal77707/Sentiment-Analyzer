from preprocessing import clean_text, script_of


def test_clean_text_normalizes_and_removes_links_mentions_and_repeated_letters():
    text = "  HELLO   https://example.com @fan haaaaaa! &amp; "

    assert clean_text(text) == "hello haaa! &"


def test_script_of_recognizes_supported_script_categories():
    assert script_of("தமிழ் படம்") == "Tamil script"
    assert script_of("vanakkam") == "English letters"
    assert script_of("வணக்கம் vanakkam") == "Mixed scripts"
    assert script_of("123 🙂") == "Other"
