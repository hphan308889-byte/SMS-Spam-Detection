import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

from src.config import (
    RANDOM_STATE, MAX_FEATURES, NGRAM_RANGE,
    MODEL_DIR, PROCESSED_DATA_DIR, FIGURE_DIR
)
from src.data_loader import load_dataset
from src.preprocessing import prepare_features
from src.evaluate import calculate_metrics, save_confusion_matrix


def build_models():
    return {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "linear_svm": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=MAX_FEATURES,
            ngram_range=NGRAM_RANGE,
            sublinear_tf=True,
        )),
        ("classifier", classifier),
    ])


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = prepare_features(df)

    # 70% train, 15% validation, 15% untouched test.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=(0.15 / 0.85),
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    validation_results = []
    best_f1 = -1.0
    best_name = None

    # Select the model using validation data only.
    for name, classifier in build_models().items():
        pipeline = make_pipeline(classifier)

        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = time.perf_counter() - start

        val_predictions = pipeline.predict(X_val)
        metrics = calculate_metrics(y_val, val_predictions)
        metrics["model"] = name
        metrics["training_seconds"] = training_seconds
        validation_results.append(metrics)

        print(f"\n=== Validation: {name} ===")
        print(classification_report(
            y_val,
            val_predictions,
            target_names=["Ham", "Spam"],
            zero_division=0,
        ))

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = name

    validation_df = pd.DataFrame(validation_results)
    validation_df = validation_df[
        ["model", "accuracy", "precision", "recall",
         "f1_score", "training_seconds"]
    ]
    validation_df.to_csv(
        PROCESSED_DATA_DIR / "validation_model_comparison.csv",
        index=False,
    )

    # Refit the selected model on train + validation, then test once.
    final_model = make_pipeline(build_models()[best_name])
    final_model.fit(X_train_val, y_train_val)
    test_predictions = final_model.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)

    save_confusion_matrix(
        y_test,
        test_predictions,
        FIGURE_DIR / "final_test_confusion_matrix.png",
        f"Final Test Confusion Matrix - {best_name}",
    )

    joblib.dump(final_model, MODEL_DIR / "spam_classifier.joblib")
    (MODEL_DIR / "best_model_name.txt").write_text(best_name, encoding="utf-8")

    test_df = pd.DataFrame([{
        "selected_model": best_name,
        **test_metrics,
    }])
    test_df.to_csv(PROCESSED_DATA_DIR / "final_test_metrics.csv", index=False)

    print("\nValidation comparison:")
    print(validation_df.to_string(index=False))
    print("\nSelected model:", best_name)
    print("\nFinal held-out test metrics:")
    print(test_df.to_string(index=False))
    print("\nFinal test classification report:")
    print(classification_report(
        y_test,
        test_predictions,
        target_names=["Ham", "Spam"],
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
