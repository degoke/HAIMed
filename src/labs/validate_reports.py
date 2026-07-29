import argparse
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report-directory",
        required=True,
    )
    parser.add_argument(
        "--schema",
        required=True,
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def expected_flag(
    value: float,
    low: float | None,
    high: float | None,
) -> str:
    if low is None and high is None:
        return "unknown"

    if low is not None and value < low:
        return "low"

    if high is not None and value > high:
        return "high"

    return "normal"


def main() -> None:
    args = parse_arguments()

    report_directory = Path(
        args.report_directory
    )

    schema = read_json(Path(args.schema))
    validator = Draft202012Validator(schema)

    checked = 0
    errors = []
    report_ids = set()

    for path in sorted(
        report_directory.rglob("*.json")
    ):
        report = read_json(path)
        report_id = report.get("report_id")

        if report_id in report_ids:
            errors.append(
                {
                    "path": str(path),
                    "reason": "duplicate_report_id",
                    "report_id": report_id,
                }
            )

        report_ids.add(report_id)

        for error in validator.iter_errors(report):
            errors.append(
                {
                    "path": str(path),
                    "reason": "schema_error",
                    "field": list(
                        error.absolute_path
                    ),
                    "message": error.message,
                }
            )

        for index, test in enumerate(
            report.get("tests", [])
        ):
            correct_flag = expected_flag(
                value=test["value"],
                low=test["reference_low"],
                high=test["reference_high"],
            )

            if test["flag"] != correct_flag:
                errors.append(
                    {
                        "path": str(path),
                        "reason": "incorrect_flag",
                        "test_index": index,
                        "stored": test["flag"],
                        "expected": correct_flag,
                    }
                )

        checked += 1

    print(f"Reports checked: {checked}")
    print(f"Validation errors: {len(errors)}")

    for error in errors[:20]:
        print(json.dumps(error))

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
