"""Character n-gram TF-IDF: learns pieces of words, which helps with Tanglish spellings."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=80_000, sublinear_tf=True)
