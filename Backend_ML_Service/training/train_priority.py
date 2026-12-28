"""Train Priority Prediction model (TF-IDF + Random Forest Classifier)."""

import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from app.services.priority_prediction import PRIORITY_LEVELS
from training.common import build_arg_parser, load_labelled_dataset, train_and_evaluate

DEFAULT_DATA_PATH = Path("training_data/priority_training.csv")
DEFAULT_OUTPUT_PATH = Path("app/models/priority_model.joblib")


def main() -> int:
    parser = build_arg_parser(
        description="Train TF-IDF + Random Forest email priority prediction model.",
        default_data=DEFAULT_DATA_PATH,
        default_output=DEFAULT_OUTPUT_PATH,
    )
    args = parser.parse_args()

    try:
        texts, labels = load_labelled_dataset(
            csv_path=args.data_path,
            label_column="priority",
            allowed_labels=PRIORITY_LEVELS,
            normalizer=lambda v: str(v).strip().upper(),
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
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=args.random_state,
                    n_jobs=-1,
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
