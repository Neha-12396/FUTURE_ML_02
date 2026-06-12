"""Configurable NLP preprocessing with resilient NLTK and spaCy support."""

from __future__ import annotations

import re
import string
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Use NLTK stopwords when available, otherwise sklearn's bundled list."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except (ImportError, LookupError):
        return set(ENGLISH_STOP_WORDS)


@lru_cache(maxsize=1)
def get_spacy_pipeline():
    """Load a lightweight spaCy tokenizer without requiring a model download."""
    try:
        import spacy

        try:
            return spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except OSError:
            return spacy.blank("en")
    except ImportError:
        return None


def tokenize(text: str, engine: str = "nltk") -> list[str]:
    """Tokenize text using NLTK, spaCy, or a regex fallback."""
    value = str(text)
    if engine.lower() == "spacy":
        pipeline = get_spacy_pipeline()
        if pipeline is not None:
            return [token.text for token in pipeline(value) if not token.is_space]

    try:
        from nltk.tokenize import wordpunct_tokenize

        return wordpunct_tokenize(value)
    except ImportError:
        return re.findall(r"\b[a-zA-Z][a-zA-Z0-9']*\b", value)


def clean_text(
    text: str,
    *,
    remove_stopwords: bool = True,
    lemmatize: bool = False,
    stem: bool = False,
    tokenizer: str = "nltk",
) -> str:
    """Normalize a support ticket for feature extraction."""
    value = str(text).lower()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\S+@\S+", " ", value)
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    tokens = [token for token in tokenize(value, tokenizer) if token.isalnum()]
    if remove_stopwords:
        stop_words = get_stopwords()
        tokens = [token for token in tokens if token not in stop_words]

    if lemmatize:
        pipeline = get_spacy_pipeline()
        if pipeline is not None and pipeline.has_pipe("lemmatizer"):
            document = pipeline(" ".join(tokens))
            tokens = [token.lemma_ if token.lemma_ != "-PRON-" else token.text for token in document]

    if stem:
        try:
            from nltk.stem import PorterStemmer

            stemmer = PorterStemmer()
            tokens = [stemmer.stem(token) for token in tokens]
        except ImportError:
            pass

    return " ".join(tokens)


def preprocess_series(series, **options):
    """Apply text cleaning to a pandas Series."""
    return series.fillna("").astype(str).map(lambda text: clean_text(text, **options))
