"""TF-IDF feature engineering and keyword analysis."""

from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> TfidfVectorizer:
    """Create a support-ticket-oriented TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.98,
        sublinear_tf=True,
    )


def fit_transform_texts(texts, **vectorizer_options):
    """Fit TF-IDF and return the vectorizer plus sparse feature matrix."""
    vectorizer = build_vectorizer(**vectorizer_options)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def top_tfidf_terms(vectorizer: TfidfVectorizer, matrix, limit: int = 20) -> pd.DataFrame:
    """Rank terms by their average TF-IDF importance."""
    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda item: item[1], reverse=True)[:limit]
    return pd.DataFrame(ranked, columns=["Term", "TF-IDF Score"])


def word_frequencies(texts, limit: int = 20) -> pd.DataFrame:
    """Count frequent cleaned terms across the ticket corpus."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(str(text).split())
    return pd.DataFrame(counter.most_common(limit), columns=["Term", "Frequency"])
