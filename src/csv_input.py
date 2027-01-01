"""Read and validate an uploaded UTF-8 CSV."""
from io import BytesIO

import pandas as pd


def read_comments_csv(content):
    try:
        data = pd.read_csv(BytesIO(content), encoding="utf-8-sig", on_bad_lines="error")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(
            "Could not read this file. Save it as 'CSV UTF-8' and upload again."
        ) from error

    if data.empty or not len(data.columns):
        raise ValueError("This CSV has no comment rows.")
    return data
