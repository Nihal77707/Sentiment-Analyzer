import pytest

from csv_input import read_comments_csv


def test_read_comments_csv_accepts_utf8_and_utf8_bom():
    data = read_comments_csv(b"\xef\xbb\xbfcomment\nhello movie\n")

    assert data.to_dict("records") == [{"comment": "hello movie"}]


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"comment\n",
        b"\xff\xfe",
        b'comment,score\n"unfinished,1\n',
    ],
)
def test_read_comments_csv_rejects_empty_or_bad_input(content):
    with pytest.raises(ValueError, match="Could not read|no comment rows"):
        read_comments_csv(content)
