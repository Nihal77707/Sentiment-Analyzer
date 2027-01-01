from preprocessing import script_of


def test_script_of_recognizes_supported_script_categories():
    assert script_of("தமிழ் படம்") == "Tamil script"
    assert script_of("vanakkam") == "English letters"
    assert script_of("வணக்கம் vanakkam") == "Mixed scripts"
    assert script_of("123 🙂") == "Other"
