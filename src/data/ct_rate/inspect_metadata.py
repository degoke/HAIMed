import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-directory",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--sample-rows",
        type=int,
        default=3,
    )

    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def inspect_column(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, Any]:
    series = frame[column]

    non_null = series.dropna()

    unique_count = int(
        non_null.nunique()
    )

    value_counts = (
        non_null.astype(str)
        .value_counts()
        .head(20)
    )

    return {
        "name": column,
        "dtype": str(series.dtype),
        "non_null_count": int(
            series.notna().sum()
        ),
        "null_count": int(
            series.isna().sum()
        ),
        "unique_count": unique_count,
        "top_values": {
            str(key): int(value)
            for key, value in value_counts.items()
        },
    }


def inspect_csv(
    path: Path,
    sample_rows: int,
) -> dict[str, Any]:
    try:
        frame = pd.read_csv(path)

    except Exception as error:
        return {
            "path": str(path),
            "read_successful": False,
            "error": str(error),
        }

    samples = []

    for record in frame.head(
        sample_rows
    ).to_dict(orient="records"):
        samples.append(
            {
                str(key): json_safe(value)
                for key, value in record.items()
            }
        )

    return {
        "path": str(path),
        "read_successful": True,
        "rows": len(frame),
        "columns": [
            inspect_column(frame, column)
            for column in frame.columns
        ],
        "sample_rows": samples,
    }


def main() -> None:
    args = parse_arguments()

    root = Path(args.input_directory)

    csv_paths = sorted(
        root.rglob("*.csv")
    )

    if not csv_paths:
        raise FileNotFoundError(
            f"No CSV files found under {root}"
        )

    reports = [
        inspect_csv(
            path,
            sample_rows=args.sample_rows,
        )
        for path in csv_paths
    ]

    final_report = {
        "root": str(root),
        "csv_count": len(csv_paths),
        "files": reports,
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
            final_report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    for report in reports:
        print()
        print("=" * 80)
        print(f"FILE: {report['path']}")

        if not report["read_successful"]:
            print(
                f"FAILED: {report['error']}"
            )
            continue

        print(f"ROWS: {report['rows']}")
        print("COLUMNS:")

        for column in report["columns"]:
            print()
            print(f"  NAME: {column['name']}")
            print(f"  TYPE: {column['dtype']}")
            print(
                f"  NON-NULL: "
                f"{column['non_null_count']}"
            )
            print(
                f"  UNIQUE: "
                f"{column['unique_count']}"
            )
            print(
                f"  TOP VALUES: "
                f"{column['top_values']}"
            )

        print()
        print("SAMPLE ROWS:")

        for sample in report["sample_rows"]:
            print(
                json.dumps(
                    sample,
                    indent=2,
                    ensure_ascii=False,
                )
            )

    print()
    print("=" * 80)
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
