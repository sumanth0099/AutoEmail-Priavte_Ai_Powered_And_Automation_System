"""Train Phishing Detection model (TF-IDF + Logistic Regression)."""

import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from training.common import build_arg_parser, load_labelled_dataset, train_and_evaluate

DEFAULT_DATA_PATH = Path("training_data/phishing_training.csv")
DEFAULT_OUTPUT_PATH = Path("app/models/phishing_model.joblib")


def _normalize_phishing_label(value: object) -> object:
    raw = str(value).strip().lower()
    if raw in {"1", "1.0", "true", "phishing", "spam", "malicious"}:
        return 1
    if raw in {"0", "0.0", "false", "legitimate", "ham", "safe", "benign"}:
        return 0
    return raw


def main() -> int:
    parser = build_arg_parser(
        description="Train TF-IDF + Logistic Regression phishing detection model.",
        default_data=DEFAULT_DATA_PATH,
        default_output=DEFAULT_OUTPUT_PATH,
    )
    args = parser.parse_args()

    try:
        texts, labels = load_labelled_dataset(
            csv_path=args.data_path,
            label_column="is_phishing",
            allowed_labels=(0, 1),
            normalizer=_normalize_phishing_label,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=5.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=args.random_state,
                ),
            ),
        ]
    )

    train_and_evaluate(
        pipeline=pipeline,
        texts=texts,
        labels=labels,
        output_path=args.output_path,
        test_size=args.test_size,
        random_state=args.random_state,
        binary_positive_label=1,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
