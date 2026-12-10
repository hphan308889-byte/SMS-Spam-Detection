import time
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

from src.config import (
    RANDOM_STATE, TEST_SIZE, CV_FOLDS, MAX_FEATURES, NGRAM_RANGE, TOKEN_PATTERN,
    MODEL_DIR, PROCESSED_DATA_DIR, FIGURE_DIR
)
from src.data_loader import load_dataset
from src.preprocessing import prepare_features, clean_text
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
            preprocessor=clean_text,
            token_pattern=TOKEN_PATTERN,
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
    print(f"Messages after de-duplication: {len(df)}")

    # 85% for model selection (cross-validation), 15% untouched test set.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Select the model with stratified CV on the development set only.
    # The vectorizer is inside the pipeline, so it is re-fitted per fold.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1_score": "f1",
    }

    rows = []
    best_f1 = -1.0
    best_name = None

    for name, classifier in build_models().items():
        start = time.perf_counter()
        scores = cross_validate(
            make_pipeline(classifier), X_dev, y_dev, cv=cv, scoring=scoring
        )
        elapsed = time.perf_counter() - start

        row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[metric] = values.mean()
            row[f"{metric}_std"] = values.std()
        row["cv_seconds"] = elapsed
        rows.append(row)

        print(f"\n=== {CV_FOLDS}-fold CV: {name} ===")
        print(f"F1 (Spam): {row['f1_score']:.4f} +/- {row['f1_score_std']:.4f}")

        if row["f1_score"] > best_f1:
            best_f1 = row["f1_score"]
            best_name = name

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(PROCESSED_DATA_DIR / "cv_model_comparison.csv", index=False)

    # Refit the selected model on the whole development set, then test once.
    final_model = make_pipeline(build_models()[best_name])
    final_model.fit(X_dev, y_dev)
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

    print("\nCross-validation comparison (mean over folds):")
    print(cv_df[["model", "accuracy", "precision", "recall", "f1_score",
                 "f1_score_std"]].to_string(index=False))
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
