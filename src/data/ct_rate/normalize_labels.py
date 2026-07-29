import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.ct_rate.identifiers import (
    parse_study_or_volume_id,
)
from src.data.ct_rate.load_config import load_config


NORMALIZED_CONDITIONS = (
    "pleural_effusion",
    "lung_nodule",
    "cardiomegaly",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load CT-RATE label files, normalize their identifiers "
            "and convert selected condition labels to 0 or 1."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--metadata-root",
        required=True,
    )

    parser.add_argument(
        "--catalogue",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--rejected-output",
        required=True,
    )

    return parser.parse_args()


def comparable_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "<missing>"

        if float(value).is_integer():
            return str(int(value))

        return str(float(value)).casefold()

    return str(value).strip().casefold()


def build_allowed_values(
    values: list[Any],
) -> set[str]:
    return {
        comparable_value(value)
        for value in values
    }


def normalize_binary_label(
    value: Any,
    positive_values: set[str],
    negative_values: set[str],
) -> int:
    if pd.isna(value):
        raise ValueError("Label is missing.")

    comparable = comparable_value(value)

    if comparable in positive_values:
        return 1

    if comparable in negative_values:
        return 0

    raise ValueError(
        f"Unsupported label value: {value!r}"
    )


def resolve_label_path(
    metadata_root: Path,
    configured_path: str,
) -> Path:
    candidate = metadata_root / configured_path

    if candidate.exists():
        return candidate

    matches = [
        path
        for path in metadata_root.rglob(
            Path(configured_path).name
        )
        if path.is_file()
    ]

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"Configured label file was not found: "
            f"{configured_path!r}"
        )

    raise RuntimeError(
        f"Configured label filename is ambiguous: "
        f"{configured_path!r}. Matches: "
        f"{[str(path) for path in matches]}"
    )


def validate_configuration(
    config: dict,
) -> None:
    labels = config.get("labels")

    if not isinstance(labels, dict):
        raise ValueError(
            "The config requires a top-level labels section."
        )

    for key in ("train_file", "valid_file"):
        if not labels.get(key):
            raise ValueError(
                f"Config is missing labels.{key}"
            )

    selection = config["selection"]

    identifier_column = (
        selection.get("identifiers", {})
        .get("volume_id_column")
    )

    if not identifier_column:
        raise ValueError(
            "selection.identifiers.volume_id_column "
            "is missing."
        )

    for condition in NORMALIZED_CONDITIONS:
        condition_config = (
            selection.get("conditions", {})
            .get(condition, {})
        )

        if not condition_config.get(
            "source_column"
        ):
            raise ValueError(
                f"Missing source column for {condition}"
            )

    label_values = selection.get(
        "label_values",
        {}
    )

    if not label_values.get("positive"):
        raise ValueError(
            "selection.label_values.positive is missing"
        )

    if not label_values.get("negative"):
        raise ValueError(
            "selection.label_values.negative is missing"
        )


def load_one_label_file(
    path: Path,
    source_file_role: str,
    identifier_column: str,
    source_columns: dict[str, str],
    positive_values: set[str],
    negative_values: set[str],
) -> tuple[list[dict], list[dict]]:
    frame = pd.read_csv(path)

    required_columns = {
        identifier_column,
        *source_columns.values(),
    }

    missing_columns = (
        required_columns - set(frame.columns)
    )

    if missing_columns:
        raise KeyError(
            f"{path} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    records: list[dict] = []
    rejected: list[dict] = []

    for row_index, row in frame.iterrows():
        source_identifier = row[
            identifier_column
        ]

        try:
            parsed = parse_study_or_volume_id(
                source_identifier
            )

            normalized = {}

            for condition, source_column in (
                source_columns.items()
            ):
                normalized[condition] = (
                    normalize_binary_label(
                        row[source_column],
                        positive_values=(
                            positive_values
                        ),
                        negative_values=(
                            negative_values
                        ),
                    )
                )

        except Exception as error:
            rejected.append(
                {
                    "source_file": str(path),
                    "source_file_role": source_file_role,
                    "source_row": int(row_index),
                    "source_identifier": (
                        None
                        if pd.isna(source_identifier)
                        else str(source_identifier)
                    ),
                    "reason": str(error),
                }
            )
            continue

        records.append(
            {
                "patient_id": parsed.patient_id,
                "study_id": parsed.study_id,
                "source_volume_id": (
                    parsed.volume_id
                ),
                "source_reconstruction_id": (
                    parsed.reconstruction_id
                ),
                **normalized,
                "source_file_role": source_file_role,
                "source_file": str(path),
                "source_row": int(row_index),
                "source_identifier": str(
                    source_identifier
                ),
            }
        )

    return records, rejected


def assert_consistent_duplicate_labels(
    frame: pd.DataFrame,
) -> None:
    duplicated = frame[
        frame["study_id"].duplicated(
            keep=False
        )
    ]

    for study_id, group in duplicated.groupby(
        "study_id"
    ):
        for condition in NORMALIZED_CONDITIONS:
            if group[condition].nunique() > 1:
                raise ValueError(
                    f"Conflicting {condition} labels "
                    f"for study {study_id}:\n"
                    + group[
                        [
                            "study_id",
                            "source_identifier",
                            condition,
                            "source_file",
                        ]
                    ].to_string(index=False)
                )


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)
    validate_configuration(config)

    metadata_root = Path(
        args.metadata_root
    )

    selection = config["selection"]

    identifier_column = (
        selection["identifiers"][
            "volume_id_column"
        ]
    )

    source_columns = {
        condition: selection["conditions"][
            condition
        ]["source_column"]
        for condition in NORMALIZED_CONDITIONS
    }

    positive_values = build_allowed_values(
        selection["label_values"]["positive"]
    )
    negative_values = build_allowed_values(
        selection["label_values"]["negative"]
    )

    overlap = positive_values & negative_values

    if overlap:
        raise ValueError(
            "Positive and negative label encodings overlap: "
            f"{sorted(overlap)}"
        )

    label_files = {
        "train": resolve_label_path(
            metadata_root,
            config["labels"]["train_file"],
        ),
        "valid": resolve_label_path(
            metadata_root,
            config["labels"]["valid_file"],
        ),
    }

    records: list[dict] = []
    rejected: list[dict] = []

    for role, path in label_files.items():
        file_records, file_rejected = (
            load_one_label_file(
                path=path,
                source_file_role=role,
                identifier_column=(
                    identifier_column
                ),
                source_columns=source_columns,
                positive_values=positive_values,
                negative_values=negative_values,
            )
        )

        records.extend(file_records)
        rejected.extend(file_rejected)

    if not records:
        raise RuntimeError(
            "No labels were successfully normalized."
        )

    frame = pd.DataFrame.from_records(records)

    assert_consistent_duplicate_labels(frame)

    # One normalized label row per study.
    frame = (
        frame.sort_values(
            [
                "study_id",
                "source_reconstruction_id",
                "source_file",
                "source_row",
            ],
            na_position="last",
        )
        .drop_duplicates(
            subset=["study_id"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    catalogue = pd.read_csv(
        args.catalogue
    )

    available_studies = set(
        catalogue["study_id"]
    )

    frame["volume_available"] = (
        frame["study_id"].isin(
            available_studies
        )
    )

    unavailable_count = int(
        (~frame["volume_available"]).sum()
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        output_path,
        index=False,
    )

    rejected_path = Path(
        args.rejected_output
    )
    rejected_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rejected_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in rejected:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )
            file.write("\n")

    print("Labels normalized.")
    print()
    print(f"Rows read successfully: {len(records):,}")
    print(f"Unique studies: {len(frame):,}")
    print(f"Rejected rows: {len(rejected):,}")
    print(
        "Studies without an available volume: "
        f"{unavailable_count:,}"
    )
    print()

    for condition in NORMALIZED_CONDITIONS:
        print(condition)
        print(
            frame[condition]
            .value_counts()
            .sort_index()
            .to_string()
        )
        print()

    cross_condition_counts = (
        frame[
            list(NORMALIZED_CONDITIONS)
        ]
        .value_counts()
        .sort_index()
    )

    print("Combined label patterns:")
    print(cross_condition_counts.to_string())
    print()
    print(f"Output: {output_path}")
    print(f"Rejected rows: {rejected_path}")


if __name__ == "__main__":
    main()
