"""Text preprocessing utilities for citizen grievance NLP pipeline."""

import re
import string
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data on first import
_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]
for lookup_path, download_name in _NLTK_RESOURCES:
    try:
        nltk.data.find(lookup_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


class TextPreprocessor:
    """Clean and normalize raw citizen grievance text."""

    def __init__(self, language: str = "english"):
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        self._url_pattern = re.compile(r"https?://\S+|www\.\S+")
        self._email_pattern = re.compile(r"\S+@\S+")
        self._special_chars = re.compile(r"[^a-zA-Z0-9\s]")

    def remove_urls(self, text: str) -> str:
        return self._url_pattern.sub(" ", text)

    def remove_emails(self, text: str) -> str:
        return self._email_pattern.sub(" ", text)

    def remove_special_characters(self, text: str) -> str:
        return self._special_chars.sub(" ", text)

    def to_lowercase(self, text: str) -> str:
        return text.lower()

    def tokenize(self, text: str) -> list[str]:
        return word_tokenize(text)

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens: list[str]) -> list[str]:
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def preprocess(
        self,
        text: str,
        *,
        remove_stops: bool = True,
        lemmatize: bool = True,
    ) -> str:
        """Full preprocessing pipeline returning cleaned text string."""
        if not text or not isinstance(text, str):
            return ""

        cleaned = self.to_lowercase(text)
        cleaned = self.remove_urls(cleaned)
        cleaned = self.remove_emails(cleaned)
        cleaned = self.remove_special_characters(cleaned)
        tokens = self.tokenize(cleaned)

        if remove_stops:
            tokens = self.remove_stopwords(tokens)
        if lemmatize:
            tokens = self.lemmatize(tokens)

        return " ".join(tokens).strip()

    def preprocess_batch(self, texts: list[str], **kwargs) -> list[str]:
        return [self.preprocess(t, **kwargs) for t in texts]


def get_ngrams(tokens: list[str], n: int = 2) -> list[tuple[str, ...]]:
    """Generate n-grams from a token list."""
    if n < 1 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def extract_ngram_frequencies(
    texts: list[str],
    n: int = 2,
    top_k: int = 20,
) -> list[tuple[tuple[str, ...], int]]:
    """Count top-k n-gram frequencies across a corpus."""
    from collections import Counter

    counter: Counter = Counter()
    preprocessor = TextPreprocessor()

    for text in texts:
        tokens = preprocessor.tokenize(preprocessor.preprocess(text, remove_stops=False))
        counter.update(get_ngrams(tokens, n))

    return counter.most_common(top_k)
