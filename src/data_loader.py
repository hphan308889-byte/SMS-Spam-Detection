
from pathlib import Path
import csv
import io
import zipfile

import pandas as pd

from src.config import DEFAULT_DATA_CANDIDATES, ABAYOMI_DATA_ZIP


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
        "Dataset not found. Put UCI's SMSSpamCollection "
        "or a CSV such as spam.csv inside data/raw/."
    )


def read_base_dataset(path: Path) -> pd.DataFrame:
    if path.name == "SMSSpamCollection":
        try:
            df = pd.read_csv(
                path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="utf-8",
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                path,
                sep="\t",
                header=None,
                names=["label", "message"],
                encoding="latin-1",
            )
    else:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")

        if {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]]

        elif {"v1", "v2"}.issubset(df.columns):
            df = df.rename(
                columns={"v1": "label", "v2": "message"}
            )
            df = df[["label", "message"]]

        else:
            raise ValueError(
                "CSV must contain ['label', 'message'] "
                "or ['v1', 'v2'] columns."
            )

    return df


def read_abayomi_csv(data: bytes) -> pd.DataFrame:
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = data.decode("latin-1")

    records = []

    reader = csv.reader(io.StringIO(content))

    for row in reader:
        if len(row) < 8:
            continue

        label = row[6].strip().lower()

        if label not in ["ham", "spam"]:
            continue

        message_parts = row[7:]

        # Remove empty columns at the end of each row.
        while message_parts and not message_parts[-1].strip():
            message_parts.pop()

        # Rejoin message fragments because some messages
        # contain commas that are not quoted in the CSV.
        message = ",".join(message_parts).strip()

        if not message:
            continue

        records.append({
            "label": label,
            "message": message,
        })

    return pd.DataFrame(records, columns=["label", "message"])


def read_abayomi_archive(data: bytes) -> pd.DataFrame:
    frames = []

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()

        csv_files = [
            name for name in names
            if name.lower().endswith(".csv")
        ]

        if csv_files:
            for name in csv_files:
                csv_data = archive.read(name)
                df = read_abayomi_csv(csv_data)

                if not df.empty:
                    frames.append(df)

        else:
            nested_zips = [
                name for name in names
                if name.lower().endswith(".zip")
            ]

            for name in nested_zips:
                nested_data = archive.read(name)
                df = read_abayomi_archive(nested_data)

                if not df.empty:
                    frames.append(df)

    if not frames:
        raise ValueError(
            "No valid CSV data found in Abayomi ZIP."
        )

    return pd.concat(frames, ignore_index=True)


def load_abayomi_dataset() -> pd.DataFrame:
    if not ABAYOMI_DATA_ZIP.exists():
        raise FileNotFoundError(
            f"Abayomi dataset not found: {ABAYOMI_DATA_ZIP}"
        )

    with zipfile.ZipFile(ABAYOMI_DATA_ZIP) as archive:
        frames = []

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if csv_files:
            for name in csv_files:
                df = read_abayomi_csv(archive.read(name))

                if not df.empty:
                    frames.append(df)

        else:
            nested_zips = [
                name for name in archive.namelist()
                if name.lower().endswith(".zip")
            ]

            for name in nested_zips:
                df = read_abayomi_archive(archive.read(name))

                if not df.empty:
                    frames.append(df)

        if not frames:
            raise ValueError(
                "No valid CSV data found in Abayomi dataset."
            )

        return pd.concat(frames, ignore_index=True)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["label", "message"]).copy()

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["message"] = df["message"].astype(str).str.strip()

    df = df[
        df["label"].isin(["ham", "spam"])
        & (df["message"] != "")
    ].copy()

    if df.empty:
        raise ValueError("No valid ham/spam rows found.")

    before = len(df)

    df = df.drop_duplicates(
        subset=["label", "message"]
    )

    duplicate_count = before - len(df)

    # Remove messages appearing with conflicting labels.
    conflict_mask = df.duplicated(
        subset=["message"],
        keep=False,
    )

    conflict_count = df.loc[
        conflict_mask, "message"
    ].nunique()

    df = df[~conflict_mask].copy()

    print(f"Duplicate rows removed: {duplicate_count}")
    print(f"Conflicting messages removed: {conflict_count}")

    if df.empty:
        raise ValueError("No valid messages remain after cleaning.")

    return df.reset_index(drop=True)


def load_dataset(
    path: str | Path | None = None,
    include_abayomi: bool = True,
) -> pd.DataFrame:

    base_path = find_dataset(path)

    uci_df = read_base_dataset(base_path)

    print(f"UCI dataset loaded: {len(uci_df)} messages")

    frames = [uci_df]

    if include_abayomi:
        abayomi_df = load_abayomi_dataset()

        print(
            f"Abayomi dataset loaded: {len(abayomi_df)} messages"
        )

        frames.append(abayomi_df)

    combined_df = pd.concat(
        frames,
        ignore_index=True,
    )

    print(f"Total messages before cleaning: {len(combined_df)}")

    df = clean_dataset(combined_df)

    print(f"Total messages after cleaning: {len(df)}")

    print("\nFinal label distribution:")
    print(df["label"].value_counts())

    return df
