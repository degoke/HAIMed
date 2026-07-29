import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect a CT-RATE abnormality-label CSV, "
            "including its columns, sample rows and label "
            "value distributions."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the label CSV file.",
    )

    parser.add_argument(
        "--id-column",
        default=None,
        help=(
            "Column believed to contain the CT-RATE "
            "volume identifier."
        ),
    )

    parser.add_argument(
        "--condition-column",
        action="append",
        default=[],
        help=(
            "Condition column to inspect. Repeat this "
            "argument for multiple conditions."
        ),
    )

    parser.add_argument(
        "--sample-rows",
        type=int,
        default=20,
        help="Number of sample rows to display.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path for the JSON inspection report.",
    )

    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, np.generic):
        value = value.item()

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def value_distribution(
    series: pd.Series,
) -> list[dict[str, Any]]:
    counts = series.value_counts(
        dropna=False,
    )

    distribution = []

    for value, count in counts.items():
        distribution.append(
            {
                "value": json_safe(value),
                "count": int(count),
                "percentage": round(
                    100 * int(count) / len(series),
                    4,
                ),
            }
        )

    return distribution


def inspect_column(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, Any]:
    if column not in frame.columns:
        raise KeyError(
            f"Column {column!r} does not exist. "
            f"Available columns: "
            f"{list(frame.columns)}"
        )

    series = frame[column]

    return {
        "name": column,
        "dtype": str(series.dtype),
        "rows": len(series),
        "non_null_count": int(
            series.notna().sum()
        ),
        "null_count": int(
            series.isna().sum()
        ),
        "unique_non_null_values": int(
            series.nunique(dropna=True)
        ),
        "distribution": value_distribution(
            series
        ),
    }


def validate_requested_columns(
    frame: pd.DataFrame,
    id_column: str | None,
    condition_columns: list[str],
) -> None:
    requested = []

    if id_column:
        requested.append(id_column)

    requested.extend(condition_columns)

    missing = [
        column
        for column in requested
        if column not in frame.columns
    ]

    if missing:
        available = "\n".join(
            f"  - {column!r}"
            for column in frame.columns
        )

        missing_text = ", ".join(
            repr(column)
            for column in missing
        )

        raise KeyError(
            f"Requested columns do not exist: "
            f"{missing_text}\n\n"
            f"Available columns:\n{available}"
        )


def build_sample_rows(
    frame: pd.DataFrame,
    columns: list[str],
    sample_rows: int,
) -> list[dict[str, Any]]:
    selected = frame[columns].head(
        sample_rows
    )

    records = []

    for record in selected.to_dict(
        orient="records"
    ):
        records.append(
            {
                str(key): json_safe(value)
                for key, value in record.items()
            }
        )

    return records


def main() -> None:
    args = parse_arguments()

    input_path = Path(args.input)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Label file does not exist: "
            f"{input_path}"
        )

    if input_path.suffix.casefold() != ".csv":
        raise ValueError(
            f"Expected a CSV file, got: "
            f"{input_path.suffix}"
        )

    if args.sample_rows <= 0:
        raise ValueError(
            "--sample-rows must be greater than zero"
        )

    frame = pd.read_csv(input_path)

    if frame.empty:
        raise ValueError(
            f"Label file is empty: {input_path}"
        )

    validate_requested_columns(
        frame=frame,
        id_column=args.id_column,
        condition_columns=args.condition_column,
    )

    print(f"File: {input_path}")
    print(f"Rows: {len(frame)}")
    print(f"Columns: {len(frame.columns)}")
    print()
    print("AVAILABLE COLUMNS")

    all_column_information = []

    for index, column in enumerate(
        frame.columns,
        start=1,
    ):
        column_information = {
            "position": index,
            "name": column,
            "dtype": str(
                frame[column].dtype
            ),
            "non_null_count": int(
                frame[column].notna().sum()
            ),
            "null_count": int(
                frame[column].isna().sum()
            ),
            "unique_non_null_values": int(
                frame[column].nunique(
                    dropna=True
                )
            ),
        }

        all_column_information.append(
            column_information
        )

        print(
            f"{index:>3}. "
            f"{column!r} | "
            f"dtype={column_information['dtype']} | "
            f"unique="
            f"{column_information['unique_non_null_values']} | "
            f"null="
            f"{column_information['null_count']}"
        )

    requested_columns = []

    if args.id_column:
        requested_columns.append(
            args.id_column
        )

    for column in args.condition_column:
        if column not in requested_columns:
            requested_columns.append(column)

    if requested_columns:
        sample_columns = requested_columns
    else:
        sample_columns = list(
            frame.columns
        )

    print()
    print(
        f"FIRST {min(args.sample_rows, len(frame))} "
        f"SAMPLE ROWS"
    )
    print()

    print(
        frame[sample_columns]
        .head(args.sample_rows)
        .to_string(index=False)
    )

    inspected_columns = {}

    for column in requested_columns:
        information = inspect_column(
            frame,
            column,
        )

        inspected_columns[column] = information

        print()
        print("=" * 80)
        print(f"COLUMN: {column!r}")
        print(f"Type: {information['dtype']}")
        print(
            f"Non-null values: "
            f"{information['non_null_count']}"
        )
        print(
            f"Missing values: "
            f"{information['null_count']}"
        )
        print(
            f"Unique non-null values: "
            f"{information['unique_non_null_values']}"
        )
        print()
        print("VALUE DISTRIBUTION")

        maximum_display_values = 30

        for item in information[
            "distribution"
        ][:maximum_display_values]:
            print(
                f"  {item['value']!r}: "
                f"{item['count']} "
                f"({item['percentage']}%)"
            )

        remaining = (
            len(information["distribution"])
            - maximum_display_values
        )

        if remaining > 0:
            print(
                f"  ... {remaining} additional "
                f"values omitted from terminal output"
            )

    report = {
        "schema_version": "1.0.0",
        "input_file": str(input_path),
        "rows": len(frame),
        "column_count": len(frame.columns),
        "columns": all_column_information,
        "requested": {
            "id_column": args.id_column,
            "condition_columns": (
                args.condition_column
            ),
        },
        "sample_rows": build_sample_rows(
            frame=frame,
            columns=sample_columns,
            sample_rows=args.sample_rows,
        ),
        "inspected_columns": inspected_columns,
    }

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 80)
    print(f"Inspection report: {output_path}")
    print("Inspection completed successfully.")


if __name__ == "__main__":
    main()
