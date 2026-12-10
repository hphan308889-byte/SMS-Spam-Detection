import re
import pandas as pd


def clean_text(text: str) -> str:
    """Light, conservative normalization for SMS text.

    Lowercases and collapses whitespace only. Digits, URLs, punctuation and
    negation words are kept; which tokens survive is decided by the
    vectorizer's ``token_pattern`` (see ``src.config.TOKEN_PATTERN``).

    This function is used as the vectorizer's ``preprocessor``, so training
    and the Streamlit app always apply exactly the same normalization.
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_features(df: pd.DataFrame):
    """Return raw messages and 0/1 labels (cleaning happens in the pipeline)."""
    messages = df["message"].astype(str)
    labels = df["label"].map({"ham": 0, "spam": 1})
    return messages, labels
