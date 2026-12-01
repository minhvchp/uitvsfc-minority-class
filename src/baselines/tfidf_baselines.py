"""Baseline TF-IDF + Naive Bayes / Logistic Regression / SVM (readme.md 2.5)."""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.training.metrics import compute_classification_metrics

MODEL_BUILDERS = {
    "naive_bayes": lambda: MultinomialNB(),
    "logistic_regression": lambda: LogisticRegression(max_iter=2000),
    "svm": lambda: LinearSVC(),
}


def build_vectorizer(max_features: int, ngram_range: tuple[int, int]) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range))


def train_and_eval_one(
    model_name: str,
    vectorizer: TfidfVectorizer,
    X_train_texts: list[str],
    y_train,
    X_dev_texts: list[str],
    y_dev,
    X_test_texts: list[str],
    y_test,
    label_names: list[str],
):
    X_train = vectorizer.transform(X_train_texts)
    X_dev = vectorizer.transform(X_dev_texts)
    X_test = vectorizer.transform(X_test_texts)

    model = MODEL_BUILDERS[model_name]()
    model.fit(X_train, y_train)

    dev_metrics = compute_classification_metrics(y_dev, model.predict(X_dev), label_names)
    test_metrics = compute_classification_metrics(y_test, model.predict(X_test), label_names)
    return model, {"dev": dev_metrics, "test": test_metrics}


def save_model(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path):
    return joblib.load(path)
