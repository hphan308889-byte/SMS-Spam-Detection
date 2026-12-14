from pathlib import Path
import pandas as pd

from src.config import DEFAULT_DATA_CANDIDATES


def find_dataset(path: str | Path | None = None) -> Path:
    if path is not None:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"Dataset not found: {candidate}")
        return candidate

    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Dataset not found. Put UCI's 'SMSSpamCollection' or a CSV "
        "such as 'spam.csv' inside data/raw/."
    )


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    file_path = find_dataset(path)

    # UCI original format: label<TAB>message, without a header.
    if file_path.name == "SMSSpamCollection":
        try:
            df = pd.read_csv(
                file_path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="utf-8",
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                file_path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="latin-1",
            )
    else:
        # Common Kaggle CSV format uses v1/v2 and may include extra columns.
        try:
            df = pd.read_csv(file_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding="latin-1")

        if {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]]
        elif {"v1", "v2"}.issubset(df.columns):
            df = df.rename(columns={"v1": "label", "v2": "message"})
            df = df[["label", "message"]]
        else:
            raise ValueError(
                "CSV must contain either ['label', 'message'] "
                "or ['v1', 'v2'] columns."
            )

    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str)

    # Keep only the two expected classes.
    df = df[df["label"].isin(["ham", "spam"])].copy()
    if df.empty:
        raise ValueError("No valid ham/spam rows found in the dataset.")

    # The UCI data contains many repeated messages. Keeping them would let the
    # same text land in both train and test and inflate the metrics.
    df = df.drop_duplicates(subset=["label", "message"])
    # Messages that appear with conflicting labels are ambiguous: drop them.
    df = df[~df.duplicated(subset=["message"], keep=False)]

    return df.reset_index(drop=True)
