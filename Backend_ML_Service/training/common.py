"""Shared CSV validation, splitting, evaluation, and model saving utilities."""

import argparse
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def build_arg_parser(description: str, default_data: Path, default_output: Path) -> argparse.ArgumentParser:
    """Create a standard CLI argument parser for model training scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=default_data,
        help=f"Path to labelled training CSV (default: {default_data})",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=default_output,
        help=f"Destination path for saved .joblib pipeline (default: {default_output})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for testing (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible train/test split (default: 42)",
    )
    return parser


def load_labelled_dataset(
    csv_path: Path,
    label_column: str,
    allowed_labels: Sequence,
    normalizer: Optional[Callable[[object], object]] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Load and validate a labelled email CSV dataset with subject, body, and target."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at '{csv_path}'. "
            "Provide a labelled CSV file before running training."
        )

    df = pd.read_csv(csv_path)
    required_cols = {"subject", "body", label_column}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"CSV '{csv_path}' is missing required columns: {sorted(missing_cols)}. "
            f"Expected columns: subject, body, {label_column}"
        )

    if df.empty:
        raise ValueError(
            f"Training CSV '{csv_path}' contains only headers and 0 labelled rows. "
            "Populate it with real labelled training data before running this script."
        )

    df = df.dropna(subset=[label_column]).copy()
    subjects = df["subject"].fillna("").astype(str).str.strip()
    bodies = df["body"].fillna("").astype(str).str.strip()
    texts = (subjects + "\n" + bodies).str.strip()

    non_empty_mask = texts.str.len() > 0
    texts = texts[non_empty_mask]
    labels = df.loc[non_empty_mask, label_column]

    if normalizer is not None:
        labels = labels.map(normalizer)

    invalid_labels = set(labels.unique()) - set(allowed_labels)
    if invalid_labels:
        raise ValueError(
            f"Invalid label(s) found in '{csv_path}': {sorted(map(str, invalid_labels))}. "
            f"Allowed labels: {list(allowed_labels)}"
        )

    class_counts = labels.value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            f"Training requires at least 2 distinct classes in '{csv_path}'. "
            f"Found: {class_counts.to_dict()}"
        )
    if (class_counts < 2).any():
        raise ValueError(
            f"Every class in '{csv_path}' needs at least 2 samples for stratified splitting. "
            f"Current counts: {class_counts.to_dict()}"
        )

    return texts, labels


def train_and_evaluate(
    pipeline: Pipeline,
    texts: pd.Series,
    labels: pd.Series,
    output_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    binary_positive_label: Optional[object] = None,
) -> None:
    """Split data, train pipeline, print classification metrics, and save artifact."""
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.4f}")
    print(f"Weighted F1      : {weighted_f1:.4f}")

    if binary_positive_label is not None and hasattr(pipeline, "predict_proba"):
        classes = list(pipeline.classes_)
        pos_idx = classes.index(binary_positive_label)
        y_prob = pipeline.predict_proba(X_test)[:, pos_idx]
        roc_auc = roc_auc_score((y_test == binary_positive_label).astype(int), y_prob)
        print(f"ROC-AUC          : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=pipeline.classes_))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"\nSaved trained model pipeline to: {output_path}")
