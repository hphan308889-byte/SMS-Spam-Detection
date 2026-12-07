import re
import pandas as pd


def clean_text(text: str) -> str:
    """Light, conservative normalization for SMS text.

    Keep digits, URLs, punctuation and negation words because they can
    carry useful spam-related signals. TF-IDF handles tokenization.
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_features(df: pd.DataFrame):
    cleaned = df["message"].map(clean_text)
    labels = df["label"].map({"ham": 0, "spam": 1})
    return cleaned, labels
