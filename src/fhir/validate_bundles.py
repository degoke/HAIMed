import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-directory", required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)

    if not isinstance(value, dict):
        raise ValueError("FHIR file must contain an object")

    return value


def resources_from_bundle(
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    entries = bundle.get("entry", [])
    resources = []

    for entry in entries:
        resource = entry.get("resource")

        if isinstance(resource, dict):
            resources.append(resource)

    return resources


def main() -> None:
    args = parse_arguments()
    input_directory = Path(args.input_directory)

    files = sorted(input_directory.glob("*.json"))

    if not files:
        raise FileNotFoundError(
            f"No JSON files found in {input_directory}"
        )

    patient_bundles = 0
    non_patient_files = 0
    invalid_files = 0
    resource_counts: Counter[str] = Counter()

    for path in files:
        try:
            document = load_json(path)

            if document.get("resourceType") != "Bundle":
                non_patient_files += 1
                continue

            resources = resources_from_bundle(document)

            has_patient = any(
                resource.get("resourceType") == "Patient"
                for resource in resources
            )

            if not has_patient:
                non_patient_files += 1
                continue

            patients = [
                resource
                for resource in resources
                if resource.get("resourceType") == "Patient"
            ]

            if len(patients) != 1:
                raise ValueError(
                    f"Expected one Patient; found {len(patients)}"
                )

            patient_bundles += 1

            for resource in resources:
                resource_type = resource.get(
                    "resourceType",
                    "UNKNOWN",
                )
                resource_counts[resource_type] += 1

        except (
            json.JSONDecodeError,
            OSError,
            ValueError,
        ) as error:
            invalid_files += 1
            print(f"INVALID {path.name}: {error}")

    print(f"JSON files: {len(files)}")
    print(f"Patient Bundles: {patient_bundles}")
    print(f"Other files: {non_patient_files}")
    print(f"Invalid files: {invalid_files}")
    print("\nResources:")

    for resource_type, count in resource_counts.most_common():
        print(f"  {resource_type}: {count}")

    if invalid_files:
        raise SystemExit(1)

    if patient_bundles == 0:
        raise SystemExit(
            "No patient Bundles were found"
        )


if __name__ == "__main__":
    main()
