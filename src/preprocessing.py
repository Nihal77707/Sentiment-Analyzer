"""Text cleaning shared by training and prediction, so both treat text the same way."""
import html
import re
import unicodedata


def clean_text(text):
    text = unicodedata.normalize("NFC", html.unescape(str(text)))  # one form for Tamil letters
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)             # remove links
    text = re.sub(r"@\w+", " ", text)                              # remove user mentions
    text = re.sub(r"(.)\1{3,}", r"\1\1\1", text)                   # semmaaaaaa -> semmaaa
    return re.sub(r"\s+", " ", text).strip().lower()               # emojis are kept


def script_of(text):
    """Which alphabet a comment uses."""
    tamil = bool(re.search(r"[\u0B80-\u0BFF]", text))
    latin = bool(re.search(r"[A-Za-z]", text))
    if tamil and latin:
        return "Mixed scripts"
    return "Tamil script" if tamil else "English letters" if latin else "Other"
