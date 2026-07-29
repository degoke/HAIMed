import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from dateutil.parser import isoparse
from jsonschema import Draft202012Validator

from src.fhir.helpers import (
    code_display,
    first_code,
    patient_name,
    reference_id,
    resource_date,
)


ALLOWED_STATUSES = {
    "final",
    "amended",
    "corrected",
}

LABORATORY_CODES = {
    "laboratory",
    "lab",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-directory",
        required=True,
    )

    parser.add_argument(
        "--patient-splits",
        required=True,
    )

    parser.add_argument(
        "--schema",
        required=True,
    )

    parser.add_argument(
        "--output-directory",
        required=True,
    )

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--rejected",
        required=True,
    )

    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def resources_from_bundle(
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        entry["resource"]
        for entry in bundle.get("entry", [])
        if isinstance(entry.get("resource"), dict)
    ]


def category_codes(
    observation: dict[str, Any],
) -> set[str]:
    result = set()

    for category in observation.get("category", []):
        text = category.get("text")

        if text:
            result.add(
                str(text).strip().lower()
            )

        for coding in category.get("coding", []):
            code = coding.get("code")
            display = coding.get("display")

            if code:
                result.add(
                    str(code).strip().lower()
                )

            if display:
                result.add(
                    str(display).strip().lower()
                )

    return result


def is_laboratory_observation(
    observation: dict[str, Any],
) -> bool:
    categories = category_codes(observation)

    return any(
        code in LABORATORY_CODES
        or "laboratory" in code
        for code in categories
    )


def quantity(
    observation: dict[str, Any],
) -> dict[str, Any] | None:
    value_quantity = observation.get(
        "valueQuantity"
    )

    if not isinstance(value_quantity, dict):
        return None

    value = value_quantity.get("value")

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if not isinstance(value, (int, float)):
        return None

    unit = (
        value_quantity.get("unit")
        or value_quantity.get("code")
    )

    return {
        "value": value,
        "unit": unit,
    }


def observation_name(
    observation: dict[str, Any],
) -> str | None:
    return code_display(
        observation.get("code")
    )


def observation_date(
    observation: dict[str, Any],
) -> str | None:
    return resource_date(observation)


def valid_datetime(value: str | None) -> bool:
    if not value:
        return False

    try:
        isoparse(value)
        return True
    except (TypeError, ValueError):
        return False


def reference_range(
    observation: dict[str, Any],
) -> tuple[
    float | None,
    float | None,
]:
    ranges = observation.get(
        "referenceRange",
        [],
    )

    if not ranges:
        return None, None

    selected = ranges[0]

    low = selected.get(
        "low",
        {},
    ).get("value")

    high = selected.get(
        "high",
        {},
    ).get("value")

    if not isinstance(low, (int, float)):
        low = None

    if not isinstance(high, (int, float)):
        high = None

    return low, high


def determine_flag(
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


def qualifies(
    observation: dict[str, Any],
    referenced_by_report: bool,
) -> tuple[bool, str | None]:
    if observation.get("resourceType") != "Observation":
        return False, "not_an_observation"

    if observation.get("status") not in ALLOWED_STATUSES:
        return False, "unsupported_status"

    observation_id = observation.get("id")

    if not observation_id:
        return False, "missing_observation_id"

    if not observation_name(observation):
        return False, "missing_test_name"

    if not valid_datetime(
        observation_date(observation)
    ):
        return False, "missing_or_invalid_date"

    result = quantity(observation)

    if result is None:
        return False, "missing_numeric_quantity"

    if (
        not referenced_by_report
        and not is_laboratory_observation(observation)
    ):
        return False, "not_laboratory"

    # Synthea generally supplies units for numeric laboratory
    # results. A missing unit is rejected here rather than guessed.
    if not result["unit"]:
        return False, "missing_unit"

    return True, None


def normalized_test(
    observation: dict[str, Any],
) -> dict[str, Any]:
    result = quantity(observation)

    if result is None:
        raise ValueError(
            "Observation has no numeric quantity."
        )

    coding = first_code(
        observation.get("code")
    ) or {}

    low, high = reference_range(observation)

    return {
        "name": observation_name(observation),
        "code": coding.get("code"),
        "system": coding.get("system"),
        "value": result["value"],
        "unit": result["unit"],
        "reference_low": low,
        "reference_high": high,
        "flag": determine_flag(
            result["value"],
            low,
            high,
        ),
        "source_observation_id": observation["id"],
    }


def stable_report_id(
    patient_id: str,
    grouping_method: str,
    grouping_identifier: str,
    observation_ids: list[str],
) -> str:
    identity = "|".join(
        [
            patient_id,
            grouping_method,
            grouping_identifier,
            *sorted(observation_ids),
        ]
    )

    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:16]

    return f"synthea-lab-{digest}"


def patient_identifier(
    patient: dict[str, Any],
) -> str:
    for identifier in patient.get(
        "identifier",
        [],
    ):
        value = identifier.get("value")

        if value:
            return str(value)

    patient_id = patient.get("id")

    if not patient_id:
        raise ValueError(
            "Patient has neither identifier nor ID."
        )

    return str(patient_id)


def specimen_display(
    diagnostic_report: dict[str, Any],
    specimen_index: dict[str, dict[str, Any]],
) -> str | None:
    for reference in diagnostic_report.get(
        "specimen",
        [],
    ):
        specimen_id = reference_id(reference)
        specimen = specimen_index.get(
            specimen_id or ""
        )

        if not specimen:
            continue

        display = code_display(
            specimen.get("type")
        )

        if display:
            return display

    return None


def collection_time_for_group(
    observations: list[dict[str, Any]],
    fallback: str | None = None,
) -> str | None:
    dates = [
        observation_date(observation)
        for observation in observations
        if observation_date(observation)
    ]

    if dates:
        return min(
            dates,
            key=isoparse,
        )

    return fallback


def build_report(
    patient: dict[str, Any],
    bundle_path: Path,
    observations: list[dict[str, Any]],
    grouping_method: str,
    grouping_identifier: str,
    source_diagnostic_report_id: str | None,
    specimen: str | None,
    fallback_date: str | None,
) -> dict[str, Any]:
    patient_id = patient["id"]

    observation_ids = [
        observation["id"]
        for observation in observations
    ]

    report_id = stable_report_id(
        patient_id=patient_id,
        grouping_method=grouping_method,
        grouping_identifier=grouping_identifier,
        observation_ids=observation_ids,
    )

    tests = [
        normalized_test(observation)
        for observation in observations
    ]

    tests.sort(
        key=lambda test: (
            test["name"],
            test["source_observation_id"],
        )
    )

    return {
        "schema_version": "1.0.0",
        "report_id": report_id,
        "patient": {
            "name": patient_name(patient),
            "identifier": patient_identifier(
                patient
            ),
        },
        "specimen": specimen,
        "collection_time": collection_time_for_group(
            observations,
            fallback=fallback_date,
        ),
        "tests": tests,
        "provenance": {
            "dataset_id": "synthea",
            "patient_id": patient_id,
            "source_bundle": str(bundle_path),
            "grouping_method": grouping_method,
            "source_diagnostic_report_id": (
                source_diagnostic_report_id
            ),
        },
    }


def date_group_key(
    observation: dict[str, Any],
) -> str:
    value = observation_date(observation)

    if not value:
        return "unknown-date"

    parsed: datetime = isoparse(value)

    # Group by calendar day, not exact second.
    return parsed.date().isoformat()


def extract_from_bundle(
    bundle_path: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    bundle = read_json(bundle_path)
    resources = resources_from_bundle(bundle)

    patients = [
        resource
        for resource in resources
        if resource.get("resourceType") == "Patient"
    ]

    if len(patients) != 1:
        return [], [
            {
                "source_bundle": str(bundle_path),
                "reason": (
                    "expected_exactly_one_patient"
                ),
            }
        ]

    patient = patients[0]

    observations = [
        resource
        for resource in resources
        if resource.get("resourceType") == "Observation"
        and resource.get("id")
    ]

    observation_index = {
        observation["id"]: observation
        for observation in observations
    }

    specimen_index = {
        resource["id"]: resource
        for resource in resources
        if resource.get("resourceType") == "Specimen"
        and resource.get("id")
    }

    diagnostic_reports = [
        resource
        for resource in resources
        if (
            resource.get("resourceType")
            == "DiagnosticReport"
        )
    ]

    reports = []
    rejected = []
    consumed_observation_ids = set()

    for diagnostic_report in diagnostic_reports:
        diagnostic_report_id = (
            diagnostic_report.get("id")
        )

        referenced_observations = []

        for reference in diagnostic_report.get(
            "result",
            [],
        ):
            observation_id = reference_id(reference)
            observation = observation_index.get(
                observation_id or ""
            )

            if not observation:
                continue

            accepted, reason = qualifies(
                observation,
                referenced_by_report=True,
            )

            if accepted:
                referenced_observations.append(
                    observation
                )
            else:
                rejected.append(
                    {
                        "source_bundle": str(
                            bundle_path
                        ),
                        "patient_id": patient.get("id"),
                        "observation_id": (
                            observation_id
                        ),
                        "diagnostic_report_id": (
                            diagnostic_report_id
                        ),
                        "reason": reason,
                    }
                )

        if not referenced_observations:
            continue

        grouping_identifier = (
            diagnostic_report_id
            or ",".join(
                sorted(
                    observation["id"]
                    for observation
                    in referenced_observations
                )
            )
        )

        report = build_report(
            patient=patient,
            bundle_path=bundle_path,
            observations=referenced_observations,
            grouping_method="diagnostic_report",
            grouping_identifier=(
                grouping_identifier
            ),
            source_diagnostic_report_id=(
                diagnostic_report_id
            ),
            specimen=specimen_display(
                diagnostic_report,
                specimen_index,
            ),
            fallback_date=resource_date(
                diagnostic_report
            ),
        )

        reports.append(report)

        consumed_observation_ids.update(
            observation["id"]
            for observation in referenced_observations
        )

    fallback_groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = defaultdict(list)

    for observation in observations:
        observation_id = observation["id"]

        if observation_id in consumed_observation_ids:
            continue

        accepted, reason = qualifies(
            observation,
            referenced_by_report=False,
        )

        if not accepted:
            if (
                is_laboratory_observation(observation)
                or quantity(observation) is not None
            ):
                rejected.append(
                    {
                        "source_bundle": str(
                            bundle_path
                        ),
                        "patient_id": patient.get("id"),
                        "observation_id": (
                            observation_id
                        ),
                        "diagnostic_report_id": None,
                        "reason": reason,
                    }
                )

            continue

        encounter_id = (
            reference_id(
                observation.get("encounter")
            )
            or "no-encounter"
        )

        collection_date = date_group_key(
            observation
        )

        fallback_groups[
            (
                encounter_id,
                collection_date,
            )
        ].append(observation)

    for (
        encounter_id,
        collection_date,
    ), grouped_observations in sorted(
        fallback_groups.items()
    ):
        grouping_identifier = (
            f"{encounter_id}:{collection_date}"
        )

        report = build_report(
            patient=patient,
            bundle_path=bundle_path,
            observations=grouped_observations,
            grouping_method="encounter_and_date",
            grouping_identifier=(
                grouping_identifier
            ),
            source_diagnostic_report_id=None,
            specimen=None,
            fallback_date=collection_date,
        )

        reports.append(report)

    return reports, rejected


def load_splits(
    path: Path,
) -> dict[str, str]:
    value = read_json(path)

    return {
        item["patient_id"]: item["split"]
        for item in value["patients"]
    }


def main() -> None:
    args = parse_arguments()

    input_directory = Path(
        args.input_directory
    )

    output_directory = Path(
        args.output_directory
    )

    schema = read_json(Path(args.schema))
    validator = Draft202012Validator(schema)

    patient_splits = load_splits(
        Path(args.patient_splits)
    )

    manifest_items = []
    rejected_items = []
    seen_report_ids = set()

    split_counts = {
        "train": 0,
        "validation": 0,
        "test": 0,
    }

    for bundle_path in sorted(
        input_directory.glob("*.json")
    ):
        reports, rejected = extract_from_bundle(
            bundle_path
        )

        rejected_items.extend(rejected)

        for report in reports:
            report_id = report["report_id"]
            patient_id = report[
                "provenance"
            ]["patient_id"]

            split = patient_splits.get(patient_id)

            if split is None:
                rejected_items.append(
                    {
                        "source_bundle": str(
                            bundle_path
                        ),
                        "patient_id": patient_id,
                        "report_id": report_id,
                        "reason": (
                            "patient_missing_from_split"
                        ),
                    }
                )
                continue

            if report_id in seen_report_ids:
                raise ValueError(
                    f"Duplicate report ID: {report_id}"
                )

            seen_report_ids.add(report_id)

            errors = sorted(
                validator.iter_errors(report),
                key=lambda error: list(
                    error.absolute_path
                ),
            )

            if errors:
                rejected_items.append(
                    {
                        "source_bundle": str(
                            bundle_path
                        ),
                        "patient_id": patient_id,
                        "report_id": report_id,
                        "reason": (
                            "schema_validation_failed"
                        ),
                        "schema_errors": [
                            {
                                "path": list(
                                    error.absolute_path
                                ),
                                "message": (
                                    error.message
                                ),
                            }
                            for error in errors
                        ],
                    }
                )
                continue

            report_path = (
                output_directory
                / split
                / f"{report_id}.json"
            )

            write_json(report_path, report)

            manifest_items.append(
                {
                    "report_id": report_id,
                    "patient_id": patient_id,
                    "split": split,
                    "canonical_path": str(
                        report_path
                    ),
                    "test_count": len(
                        report["tests"]
                    ),
                    "grouping_method": report[
                        "provenance"
                    ]["grouping_method"],
                }
            )

            split_counts[split] += 1

    write_json(
        Path(args.manifest),
        {
            "schema_version": "1.0.0",
            "reports": manifest_items,
            "counts": split_counts,
            "rejected_count": len(
                rejected_items
            ),
        },
    )

    write_json(
        Path(args.rejected),
        {
            "schema_version": "1.0.0",
            "rejected": rejected_items,
        },
    )

    print(
        f"Canonical reports: "
        f"{len(manifest_items)}"
    )
    print(f"Train: {split_counts['train']}")
    print(
        f"Validation: "
        f"{split_counts['validation']}"
    )
    print(f"Test: {split_counts['test']}")
    print(f"Rejected items: {len(rejected_items)}")


if __name__ == "__main__":
    main()
