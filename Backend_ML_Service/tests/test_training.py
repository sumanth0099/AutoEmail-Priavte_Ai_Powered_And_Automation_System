"""Tests for CSV dataset validation and training helpers."""

from pathlib import Path

import pytest

from training.common import load_labelled_dataset


def test_load_labelled_dataset_rejects_header_only_template(tmp_path: Path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("subject,body,email_category\n", encoding="utf-8")

    with pytest.raises(ValueError, match="0 labelled rows"):
        load_labelled_dataset(
            csv_path=csv_file,
            label_column="email_category",
            allowed_labels=("SALES", "SUPPORT"),
        )


def test_load_labelled_dataset_rejects_invalid_labels(tmp_path: Path):
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_text(
        "subject,body,priority\n"
        "Hello,Need help,HIGH\n"
        "Hello,Need help,UNKNOWN_LEVEL\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid label"):
        load_labelled_dataset(
            csv_path=csv_file,
            label_column="priority",
            allowed_labels=("CRITICAL", "HIGH", "MEDIUM", "LOW"),
            normalizer=lambda v: str(v).strip().upper(),
        )
