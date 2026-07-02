"""Train sentiment / urgency classification model."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import TextPreprocessor  # noqa: E402
from src.priority import SENTIMENT_LABELS  # noqa: E402


def load_and_preprocess(csv_path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(csv_path)
    preprocessor = TextPreprocessor()
    df["clean_text"] = preprocessor.preprocess_batch(df["text"].tolist())
    df = df[df["clean_text"].str.len() > 0]
    return df["clean_text"], df["sentiment"]


def train_sentiment_model(
    data_path: Path | None = None,
    model_dir: Path | None = None,
) -> dict:
    data_path = data_path or ROOT / "data" / "raw" / "grievances.csv"
    model_dir = model_dir or ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_and_preprocess(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Emphasize minority Critical class via class_weight
    candidates = {
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("clf", MultinomialNB()),
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "svm": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("clf", LinearSVC(class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=42
            )),
        ]),
    }

    best_name, best_score, best_pipe = None, -1.0, None
    cv_results = {}

    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro")
        mean_f1 = float(scores.mean())
        cv_results[name] = {"cv_f1_macro_mean": mean_f1, "cv_f1_macro_std": float(scores.std())}
        if mean_f1 > best_score:
            best_score, best_name, best_pipe = mean_f1, name, pipe

    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=SENTIMENT_LABELS).tolist()

    metrics = {
        "task": "sentiment_classification",
        "best_model": best_name,
        "cv_results": cv_results,
        "test_f1_macro": report["macro avg"]["f1-score"],
        "test_accuracy": report["accuracy"],
        "critical_class_f1": report.get("Critical", {}).get("f1-score", 0),
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": SENTIMENT_LABELS,
    }

    joblib.dump(best_pipe, model_dir / "sentiment_model.joblib")
    with open(model_dir / "sentiment_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Best sentiment model: {best_name} (CV F1-macro: {best_score:.4f})")
    print(f"Test F1-macro: {metrics['test_f1_macro']:.4f}")
    print(f"Critical class F1: {metrics['critical_class_f1']:.4f}")
    return metrics


if __name__ == "__main__":
    train_sentiment_model()
