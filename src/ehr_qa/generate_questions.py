import argparse
import json
from pathlib import Path
from typing import Any

from dateutil.parser import isoparse


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-directory", required=True)
    parser.add_argument("--timeline-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--maximum-per-patient",
        type=int,
        default=10,
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def valid_date(value: str | None) -> bool:
    if not value:
        return False

    try:
        isoparse(value)
        return True
    except ValueError:
        return False


def evidence(
    resource_type: str,
    resource_id: str,
    path: str,
) -> dict[str, str]:
    return {
        "resource_type": resource_type,
        "resource_id": resource_id,
        "path": path,
    }


def make_example(
    patient_id: str,
    timeline: str,
    question_id: str,
    question: str,
    answer: Any,
    evidence_items: list[dict[str, str]],
    answer_type: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "example_id": (
            f"synthea-{patient_id}-{question_id}"
        ),
        "task": "ehr_qa",
        "source": {
            "dataset_id": "synthea",
            "patient_id": patient_id,
        },
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied synthetic "
                    "patient record. Return valid JSON. "
                    "Do not invent missing information."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Synthetic patient record:\n\n{timeline}"
                    f"\n\nQuestion:\n{question}"
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {"answer": answer},
                    separators=(",", ":"),
                ),
            },
        ],
        "target": {
            "answer": answer,
        },
        "evidence": evidence_items,
        "metadata": {
            "answer_type": answer_type,
            "label_origin": (
                "deterministic_fhir_extraction"
            ),
            "contains_real_patient_data": False,
        },
    }


def questions_for_patient(
    context: dict[str, Any],
    timeline: str,
) -> list[dict[str, Any]]:
    patient_id = context["patient"]["resource_id"]
    examples = []

    active_conditions = [
        condition
        for condition in context["conditions"]
        if condition["name"]
        and condition["clinical_status"]
        in {"active", "recurrence", "relapse"}
    ]

    if active_conditions:
        names = sorted(
            {
                condition["name"]
                for condition in active_conditions
            }
        )

        evidence_items = [
            evidence(
                "Condition",
                condition["resource_id"],
                "code",
            )
            for condition in active_conditions
        ]

        examples.append(
            make_example(
                patient_id,
                timeline,
                "active-conditions",
                "Which active conditions are recorded?",
                names,
                evidence_items,
                "list",
            )
        )

    allergies = [
        allergy
        for allergy in context["allergies"]
        if allergy["name"]
    ]

    examples.append(
        make_example(
            patient_id,
            timeline,
            "allergies",
            "Which allergies are recorded?",
            sorted(
                {
                    allergy["name"]
                    for allergy in allergies
                }
            ),
            [
                evidence(
                    "AllergyIntolerance",
                    allergy["resource_id"],
                    "code",
                )
                for allergy in allergies
            ],
            "list",
        )
    )

    medications = [
        medication
        for medication in context["medications"]
        if medication["name"]
    ]

    if medications:
        examples.append(
            make_example(
                patient_id,
                timeline,
                "medications",
                "Which medications are recorded?",
                sorted(
                    {
                        medication["name"]
                        for medication in medications
                    }
                ),
                [
                    evidence(
                        medication["resource_type"],
                        medication["resource_id"],
                        "medicationCodeableConcept",
                    )
                    for medication in medications
                ],
                "list",
            )
        )

    numeric_observations = [
        observation
        for observation in context["observations"]
        if observation["value"]["type"] == "quantity"
        and observation["value"]["value"] is not None
        and valid_date(observation["date"])
    ]

    if numeric_observations:
        latest = max(
            numeric_observations,
            key=lambda observation: isoparse(
                observation["date"]
            ),
        )

        answer = {
            "name": latest["name"],
            "value": latest["value"]["value"],
            "unit": latest["value"]["unit"],
            "date": latest["date"],
        }

        examples.append(
            make_example(
                patient_id,
                timeline,
                "latest-numeric-observation",
                (
                    "What is the patient's most recent "
                    "numeric observation?"
                ),
                answer,
                [
                    evidence(
                        "Observation",
                        latest["resource_id"],
                        "valueQuantity",
                    )
                ],
                "object",
            )
        )

        named_groups: dict[
            str,
            list[dict[str, Any]],
        ] = {}

        for observation in numeric_observations:
            if observation["name"]:
                named_groups.setdefault(
                    observation["name"],
                    [],
                ).append(observation)

        repeated = [
            (name, observations)
            for name, observations
            in named_groups.items()
            if len(observations) >= 2
        ]

        if repeated:
            name, observations = sorted(
                repeated,
                key=lambda pair: len(pair[1]),
                reverse=True,
            )[0]

            latest_named = max(
                observations,
                key=lambda observation: isoparse(
                    observation["date"]
                ),
            )

            answer = {
                "value": latest_named["value"]["value"],
                "unit": latest_named["value"]["unit"],
                "date": latest_named["date"],
            }

            examples.append(
                make_example(
                    patient_id,
                    timeline,
                    "latest-repeated-observation",
                    f"What is the latest recorded {name} result?",
                    answer,
                    [
                        evidence(
                            "Observation",
                            latest_named["resource_id"],
                            "valueQuantity",
                        )
                    ],
                    "object",
                )
            )

    completed_procedures = [
        procedure
        for procedure in context["procedures"]
        if procedure["name"]
        and procedure["status"] == "completed"
    ]

    if completed_procedures:
        examples.append(
            make_example(
                patient_id,
                timeline,
                "completed-procedures",
                "Which completed procedures are recorded?",
                sorted(
                    {
                        procedure["name"]
                        for procedure in completed_procedures
                    }
                ),
                [
                    evidence(
                        "Procedure",
                        procedure["resource_id"],
                        "code",
                    )
                    for procedure in completed_procedures
                ],
                "list",
            )
        )

    examples.append(
        make_example(
            patient_id,
            timeline,
            "encounter-count",
            "How many encounters are recorded?",
            len(context["encounters"]),
            [
                evidence(
                    "Encounter",
                    encounter["resource_id"],
                    "resourceType",
                )
                for encounter in context["encounters"]
            ],
            "integer",
        )
    )

    return examples


def main() -> None:
    args = parse_arguments()

    context_directory = Path(
        args.context_directory
    )

    timeline_directory = Path(
        args.timeline_directory
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = 0
    patient_counts = {}

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output:
        for context_path in sorted(
            context_directory.glob("*.json")
        ):
            context = read_json(context_path)
            patient_id = context["patient"]["resource_id"]

            timeline_path = (
                timeline_directory
                / f"{patient_id}.txt"
            )

            timeline = timeline_path.read_text(
                encoding="utf-8"
            )

            examples = questions_for_patient(
                context,
                timeline,
            )[: args.maximum_per_patient]

            patient_counts[patient_id] = len(examples)

            for example in examples:
                output.write(
                    json.dumps(
                        example,
                        ensure_ascii=False,
                    )
                )
                output.write("\n")
                total += 1

    print(f"Patients: {len(patient_counts)}")
    print(f"Questions: {total}")
    print(
        "Questions per patient: "
        f"min={min(patient_counts.values())}, "
        f"max={max(patient_counts.values())}"
    )


if __name__ == "__main__":
    main()
