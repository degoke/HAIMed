import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.fhir.helpers import (
    code_display,
    first_code,
    patient_name,
    reference_id,
    resource_date,
)


SUPPORTED_TYPES = {
    "Patient",
    "Condition",
    "MedicationRequest",
    "MedicationStatement",
    "AllergyIntolerance",
    "Encounter",
    "Observation",
    "Procedure",
    "DiagnosticReport",
    "CarePlan",
    "Medication",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-directory", required=True)
    parser.add_argument("--context-directory", required=True)
    parser.add_argument("--timeline-directory", required=True)
    parser.add_argument("--manifest", required=True)
    return parser.parse_args()


def load_bundle(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resources_from_bundle(
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        entry["resource"]
        for entry in bundle.get("entry", [])
        if isinstance(entry.get("resource"), dict)
    ]


def group_resources(
    resources: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for resource in resources:
        resource_type = resource.get("resourceType")

        if resource_type in SUPPORTED_TYPES:
            grouped[resource_type].append(resource)

    return dict(grouped)


def medication_display(
    resource: dict[str, Any],
    medication_index: dict[str, dict[str, Any]],
) -> str:
    concept = resource.get(
        "medicationCodeableConcept"
    )

    display = code_display(concept)

    if display:
        return display

    medication_id = reference_id(
        resource.get("medicationReference")
    )

    medication = medication_index.get(
        medication_id or ""
    )

    if medication:
        return (
            code_display(medication.get("code"))
            or medication_id
            or "Unknown medication"
        )

    return medication_id or "Unknown medication"


def observation_value(
    resource: dict[str, Any],
) -> dict[str, Any]:
    quantity = resource.get("valueQuantity")

    if quantity:
        return {
            "type": "quantity",
            "value": quantity.get("value"),
            "unit": (
                quantity.get("unit")
                or quantity.get("code")
            ),
        }

    if "valueString" in resource:
        return {
            "type": "string",
            "value": resource.get("valueString"),
            "unit": None,
        }

    if "valueCodeableConcept" in resource:
        return {
            "type": "code",
            "value": code_display(
                resource.get("valueCodeableConcept")
            ),
            "unit": None,
        }

    if "valueBoolean" in resource:
        return {
            "type": "boolean",
            "value": resource.get("valueBoolean"),
            "unit": None,
        }

    return {
        "type": "unknown",
        "value": None,
        "unit": None,
    }


def normalized_condition(
    resource: dict[str, Any],
) -> dict[str, Any]:
    return {
        "resource_type": "Condition",
        "resource_id": resource.get("id"),
        "name": code_display(resource.get("code")),
        "code": first_code(resource.get("code")),
        "clinical_status": code_display(
            resource.get("clinicalStatus")
        ),
        "verification_status": code_display(
            resource.get("verificationStatus")
        ),
        "onset": (
            resource.get("onsetDateTime")
            or resource.get("onsetPeriod", {}).get("start")
        ),
        "abatement": (
            resource.get("abatementDateTime")
            or resource.get("abatementPeriod", {}).get("start")
        ),
        "encounter_id": reference_id(
            resource.get("encounter")
        ),
    }


def normalized_observation(
    resource: dict[str, Any],
) -> dict[str, Any]:
    categories = [
        code_display(category)
        for category in resource.get("category", [])
    ]

    reference_range = None
    ranges = resource.get("referenceRange", [])

    if ranges:
        selected = ranges[0]
        reference_range = {
            "low": selected.get("low", {}).get("value"),
            "high": selected.get("high", {}).get("value"),
            "unit": (
                selected.get("low", {}).get("unit")
                or selected.get("high", {}).get("unit")
            ),
            "text": selected.get("text"),
        }

    return {
        "resource_type": "Observation",
        "resource_id": resource.get("id"),
        "name": code_display(resource.get("code")),
        "code": first_code(resource.get("code")),
        "status": resource.get("status"),
        "categories": [
            value for value in categories if value
        ],
        "date": resource_date(resource),
        "value": observation_value(resource),
        "reference_range": reference_range,
        "interpretation": [
            code_display(item)
            for item in resource.get(
                "interpretation",
                [],
            )
            if code_display(item)
        ],
        "encounter_id": reference_id(
            resource.get("encounter")
        ),
    }


def build_context(
    bundle_path: Path,
) -> dict[str, Any] | None:
    bundle = load_bundle(bundle_path)
    resources = resources_from_bundle(bundle)

    patients = [
        resource
        for resource in resources
        if resource.get("resourceType") == "Patient"
    ]

    if len(patients) != 1:
        return None

    patient = patients[0]
    grouped = group_resources(resources)

    medication_index = {
        resource.get("id"): resource
        for resource in grouped.get(
            "Medication",
            [],
        )
        if resource.get("id")
    }

    conditions = [
        normalized_condition(resource)
        for resource in grouped.get(
            "Condition",
            [],
        )
    ]

    medications = []

    for resource_type in (
        "MedicationRequest",
        "MedicationStatement",
    ):
        for resource in grouped.get(
            resource_type,
            [],
        ):
            medications.append(
                {
                    "resource_type": resource_type,
                    "resource_id": resource.get("id"),
                    "name": medication_display(
                        resource,
                        medication_index,
                    ),
                    "status": resource.get("status"),
                    "intent": resource.get("intent"),
                    "authored_on": resource.get(
                        "authoredOn"
                    ),
                    "effective_start": resource.get(
                        "effectivePeriod",
                        {},
                    ).get("start"),
                    "effective_end": resource.get(
                        "effectivePeriod",
                        {},
                    ).get("end"),
                    "encounter_id": reference_id(
                        resource.get("encounter")
                    ),
                }
            )

    allergies = [
        {
            "resource_type": "AllergyIntolerance",
            "resource_id": resource.get("id"),
            "name": code_display(resource.get("code")),
            "clinical_status": code_display(
                resource.get("clinicalStatus")
            ),
            "verification_status": code_display(
                resource.get("verificationStatus")
            ),
            "recorded_date": resource.get(
                "recordedDate"
            ),
        }
        for resource in grouped.get(
            "AllergyIntolerance",
            [],
        )
    ]

    encounters = [
        {
            "resource_type": "Encounter",
            "resource_id": resource.get("id"),
            "status": resource.get("status"),
            "class": (
                resource.get("class", {}).get("display")
                or resource.get("class", {}).get("code")
            ),
            "type": (
                code_display(resource.get("type", [{}])[0])
                if resource.get("type")
                else None
            ),
            "start": resource.get("period", {}).get("start"),
            "end": resource.get("period", {}).get("end"),
        }
        for resource in grouped.get("Encounter", [])
    ]

    observations = [
        normalized_observation(resource)
        for resource in grouped.get(
            "Observation",
            [],
        )
    ]

    procedures = [
        {
            "resource_type": "Procedure",
            "resource_id": resource.get("id"),
            "name": code_display(resource.get("code")),
            "status": resource.get("status"),
            "date": resource_date(resource),
            "encounter_id": reference_id(
                resource.get("encounter")
            ),
        }
        for resource in grouped.get("Procedure", [])
    ]

    diagnostic_reports = [
        {
            "resource_type": "DiagnosticReport",
            "resource_id": resource.get("id"),
            "name": code_display(resource.get("code")),
            "status": resource.get("status"),
            "date": resource_date(resource),
            "result_ids": [
                reference_id(reference)
                for reference in resource.get("result", [])
                if reference_id(reference)
            ],
            "encounter_id": reference_id(
                resource.get("encounter")
            ),
        }
        for resource in grouped.get(
            "DiagnosticReport",
            [],
        )
    ]

    care_plans = [
        {
            "resource_type": "CarePlan",
            "resource_id": resource.get("id"),
            "title": resource.get("title"),
            "description": resource.get(
                "description"
            ),
            "status": resource.get("status"),
            "intent": resource.get("intent"),
            "start": resource.get(
                "period",
                {},
            ).get("start"),
            "end": resource.get(
                "period",
                {},
            ).get("end"),
            "encounter_id": reference_id(
                resource.get("encounter")
            ),
        }
        for resource in grouped.get("CarePlan", [])
    ]

    return {
        "schema_version": "1.0.0",
        "source": {
            "dataset_id": "synthea",
            "bundle_file": str(bundle_path),
            "bundle_type": bundle.get("type"),
        },
        "patient": {
            "resource_id": patient.get("id"),
            "name": patient_name(patient),
            "gender": patient.get("gender"),
            "birth_date": patient.get("birthDate"),
            "deceased": (
                patient.get("deceasedBoolean")
                or patient.get("deceasedDateTime")
            ),
        },
        "conditions": conditions,
        "medications": medications,
        "allergies": allergies,
        "encounters": encounters,
        "observations": observations,
        "procedures": procedures,
        "diagnostic_reports": diagnostic_reports,
        "care_plans": care_plans,
    }


def render_timeline(
    context: dict[str, Any],
) -> str:
    patient = context["patient"]

    lines = [
        f"Patient: {patient['name']}",
        f"Patient ID: {patient['resource_id']}",
        f"Sex: {patient['gender'] or 'unknown'}",
        f"Birth date: {patient['birth_date'] or 'unknown'}",
        "",
        "Conditions",
    ]

    if context["conditions"]:
        for condition in context["conditions"]:
            lines.append(
                "- "
                f"{condition['name'] or 'Unknown condition'}; "
                f"status={condition['clinical_status'] or 'unknown'}; "
                f"onset={condition['onset'] or 'unknown'}"
            )
    else:
        lines.append("- None recorded")

    lines.extend(["", "Medications"])

    if context["medications"]:
        for medication in context["medications"]:
            start = (
                medication["authored_on"]
                or medication["effective_start"]
                or "unknown"
            )
            lines.append(
                "- "
                f"{medication['name']}; "
                f"status={medication['status'] or 'unknown'}; "
                f"started={start}"
            )
    else:
        lines.append("- None recorded")

    lines.extend(["", "Allergies"])

    if context["allergies"]:
        for allergy in context["allergies"]:
            lines.append(
                f"- {allergy['name'] or 'Unknown allergy'}"
            )
    else:
        lines.append("- None recorded")

    lines.extend(["", "Recent observations"])

    observations = sorted(
        context["observations"],
        key=lambda item: item["date"] or "",
        reverse=True,
    )[:20]

    if observations:
        for observation in observations:
            value = observation["value"]["value"]
            unit = observation["value"]["unit"] or ""

            lines.append(
                "- "
                f"{observation['name'] or 'Unknown observation'}: "
                f"{value if value is not None else 'unknown'} "
                f"{unit}; "
                f"collected={observation['date'] or 'unknown'}"
            )
    else:
        lines.append("- None recorded")

    lines.extend(["", "Procedures"])

    if context["procedures"]:
        for procedure in context["procedures"][-20:]:
            lines.append(
                "- "
                f"{procedure['name'] or 'Unknown procedure'}; "
                f"date={procedure['date'] or 'unknown'}"
            )
    else:
        lines.append("- None recorded")

    return "\n".join(lines)


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            value,
            file,
            indent=2,
            ensure_ascii=False,
        )


def main() -> None:
    args = parse_arguments()

    input_directory = Path(args.input_directory)
    context_directory = Path(args.context_directory)
    timeline_directory = Path(args.timeline_directory)

    manifest = []
    rejected = []

    for bundle_path in sorted(
        input_directory.glob("*.json")
    ):
        try:
            context = build_context(bundle_path)

            if context is None:
                continue

            patient_id = context["patient"]["resource_id"]

            context_path = (
                context_directory
                / f"{patient_id}.json"
            )

            timeline_path = (
                timeline_directory
                / f"{patient_id}.txt"
            )

            write_json(context_path, context)

            timeline_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            timeline_path.write_text(
                render_timeline(context),
                encoding="utf-8",
            )

            manifest.append(
                {
                    "patient_id": patient_id,
                    "bundle_path": str(bundle_path),
                    "context_path": str(context_path),
                    "timeline_path": str(timeline_path),
                    "counts": {
                        key: len(context[key])
                        for key in [
                            "conditions",
                            "medications",
                            "allergies",
                            "encounters",
                            "observations",
                            "procedures",
                            "diagnostic_reports",
                            "care_plans",
                        ]
                    },
                }
            )

        except Exception as error:
            rejected.append(
                {
                    "bundle_path": str(bundle_path),
                    "reason": str(error),
                }
            )

    write_json(
        Path(args.manifest),
        {
            "patients": manifest,
            "rejected": rejected,
        },
    )

    print(f"Contexts created: {len(manifest)}")
    print(f"Rejected: {len(rejected)}")


if __name__ == "__main__":
    main()
