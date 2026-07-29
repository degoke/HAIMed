import argparse
import json
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-file", required=True)
    parser.add_argument("--context-directory", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    context_directory = Path(
        args.context_directory
    )

    cache = {}
    checked = 0
    errors = []

    with Path(args.qa_file).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            example = json.loads(line)
            patient_id = example["source"]["patient_id"]

            if patient_id not in cache:
                context_path = (
                    context_directory
                    / f"{patient_id}.json"
                )

                context = json.loads(
                    context_path.read_text(
                        encoding="utf-8"
                    )
                )

                resource_ids = set()

                for key in [
                    "conditions",
                    "medications",
                    "allergies",
                    "encounters",
                    "observations",
                    "procedures",
                    "diagnostic_reports",
                    "care_plans",
                ]:
                    for resource in context[key]:
                        if resource["resource_id"]:
                            resource_ids.add(
                                resource["resource_id"]
                            )

                cache[patient_id] = resource_ids

            for item in example["evidence"]:
                resource_id = item["resource_id"]

                if resource_id not in cache[patient_id]:
                    errors.append(
                        {
                            "line": line_number,
                            "example_id": example[
                                "example_id"
                            ],
                            "missing_resource_id": (
                                resource_id
                            ),
                        }
                    )

            checked += 1

    print(f"Examples checked: {checked}")
    print(f"Evidence errors: {len(errors)}")

    for error in errors[:20]:
        print(error)

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
