"""Training and inference pipeline for support ticket classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from utils.feature_engineering import build_vectorizer


MODEL_FACTORIES = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1500, class_weight="balanced"),
    "Naive Bayes": lambda: MultinomialNB(alpha=0.5),
    "Linear SVM": lambda: LinearSVC(class_weight="balanced"),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    ),
}


@dataclass
class TrainingResult:
    """Artifacts and metrics generated during model training."""

    models: dict[str, Pipeline]
    comparison: pd.DataFrame
    best_model_name: str
    best_model: Pipeline
    y_test: pd.Series
    y_pred: np.ndarray
    x_test: pd.Series


def _build_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", build_vectorizer(max_features=6000, ngram_range=(1, 2))),
            ("classifier", estimator),
        ]
    )


def train_models(
    texts,
    labels,
    model_names: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingResult:
    """Train and compare multiple text classification algorithms."""
    texts = pd.Series(texts).fillna("").astype(str)
    labels = pd.Series(labels).fillna("Unknown").astype(str)
    if labels.nunique() < 2:
        raise ValueError("At least two distinct categories are required for training.")

    stratify = labels if labels.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    selected = model_names or ["Logistic Regression", "Naive Bayes"]
    models: dict[str, Pipeline] = {}
    rows: list[dict[str, float | str]] = []

    for name in selected:
        if name not in MODEL_FACTORIES:
            continue
        model = _build_pipeline(MODEL_FACTORIES[name]())
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        models[name] = model
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_test, predictions, average="weighted", zero_division=0),
            }
        )

    comparison = pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    if comparison.empty:
        raise ValueError("No supported models were selected.")

    best_name = str(comparison.iloc[0]["Model"])
    best_model = models[best_name]
    y_pred = best_model.predict(x_test)
    return TrainingResult(models, comparison, best_name, best_model, y_test, y_pred, x_test)


def predict_ticket(model: Pipeline, text: str) -> tuple[str, float, dict[str, float]]:
    """Predict category and derive a calibrated-looking confidence score."""
    category = str(model.predict([text])[0])
    classifier = model.named_steps["classifier"]
    scores: dict[str, float]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = model.classes_
    elif hasattr(classifier, "decision_function"):
        transformed = model.named_steps["tfidf"].transform([text])
        decision = np.asarray(classifier.decision_function(transformed))
        if decision.ndim == 1:
            decision = np.column_stack([-decision, decision])
        exp_scores = np.exp(decision[0] - np.max(decision[0]))
        probabilities = exp_scores / exp_scores.sum()
        classes = classifier.classes_
    else:
        probabilities = np.array([1.0])
        classes = np.array([category])

    scores = {str(label): float(score) for label, score in zip(classes, probabilities)}
    return category, float(max(scores.values())), scores


def clone_model(model: Pipeline) -> Pipeline:
    """Expose sklearn cloning for optional downstream experimentation."""
    return clone(model)
