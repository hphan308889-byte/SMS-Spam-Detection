
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import RANDOM_STATE, TEST_SIZE, MODEL_DIR, PROCESSED_DATA_DIR
from src.data_loader import load_dataset
from src.preprocessing import prepare_features


def evaluate(model, X, y, name):
    predictions = model.predict(X)

    metrics = {
        "dataset": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
    }

    print(f"\n===== {name} =====")
    for key, value in metrics.items():
        if key != "dataset":
            print(f"{key}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y,
        predictions,
        target_names=["Ham", "Spam"],
        zero_division=0,
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions))

    return metrics


def main():
    model = joblib.load(MODEL_DIR / "spam_classifier.joblib")

    df = load_dataset()
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_metrics = evaluate(
        model, X_train, y_train, "TRAIN"
    )

    test_metrics = evaluate(
        model, X_test, y_test, "TEST"
    )

    print("\n===== OVERFITTING ANALYSIS =====")

    accuracy_gap = (
        train_metrics["accuracy"] - test_metrics["accuracy"]
    )

    f1_gap = (
        train_metrics["f1_score"] - test_metrics["f1_score"]
    )

    print(f"Accuracy gap: {accuracy_gap:.4f}")
    print(f"F1-score gap: {f1_gap:.4f}")

    if f1_gap > 0.10:
        print("Warning: Possible overfitting.")
    elif f1_gap > 0.05:
        print("Notice: Some generalization gap detected.")
    else:
        print("No significant overfitting signal from F1 gap.")

    results = pd.DataFrame([
        train_metrics,
        test_metrics,
    ])

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        PROCESSED_DATA_DIR / "generalization_test.csv",
        index=False,
    )

    print("\nResults saved to generalization_test.csv")


if __name__ == "__main__":
    main()
