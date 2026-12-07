import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURE_DIR
from src.data_loader import load_dataset


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    print("Dataset shape:", df.shape)
    print("\nLabel counts:")
    print(df["label"].value_counts())
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nDuplicate rows:", df.duplicated().sum())

    df["message_length"] = df["message"].str.len()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="label", order=["ham", "spam"])
    plt.title("SMS Label Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of messages")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "label_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(
        data=df,
        x="message_length",
        hue="label",
        bins=40,
        element="step",
        stat="count",
        common_norm=False,
    )
    plt.title("SMS Message Length Distribution")
    plt.xlabel("Number of characters")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "message_length_distribution.png", dpi=150)
    plt.close()

    print(f"\nEDA figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
