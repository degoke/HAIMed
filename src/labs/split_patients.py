import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context-directory",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--seed",
        default="mini-med-vlm-patient-split-v1",
    )

    parser.add_argument(
        "--train-percentage",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--validation-percentage",
        type=int,
        default=10,
    )

    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def stable_percentage(
    patient_id: str,
    seed: str,
) -> int:
    digest = hashlib.sha256(
        f"{seed}:{patient_id}".encode("utf-8")
    ).digest()

    integer = int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )

    return integer % 100


def assign_split(
    patient_id: str,
    seed: str,
    train_percentage: int,
    validation_percentage: int,
) -> str:
    position = stable_percentage(
        patient_id,
        seed,
    )

    validation_end = (
        train_percentage
        + validation_percentage
    )

    if position < train_percentage:
        return "train"

    if position < validation_end:
        return "validation"

    return "test"


def main() -> None:
    args = parse_arguments()

    if args.train_percentage < 1:
        raise ValueError(
            "Training percentage must be positive."
        )

    if args.validation_percentage < 1:
        raise ValueError(
            "Validation percentage must be positive."
        )

    if (
        args.train_percentage
        + args.validation_percentage
        >= 100
    ):
        raise ValueError(
            "Train and validation percentages "
            "must leave space for the test split."
        )

    context_directory = Path(
        args.context_directory
    )

    assignments = []
    counts = {
        "train": 0,
        "validation": 0,
        "test": 0,
    }

    seen_patient_ids = set()

    for context_path in sorted(
        context_directory.glob("*.json")
    ):
        context = read_json(context_path)
        patient_id = context["patient"]["resource_id"]

        if not patient_id:
            raise ValueError(
                f"Missing patient ID in {context_path}"
            )

        if patient_id in seen_patient_ids:
            raise ValueError(
                f"Duplicate patient ID: {patient_id}"
            )

        seen_patient_ids.add(patient_id)

        split = assign_split(
            patient_id=patient_id,
            seed=args.seed,
            train_percentage=args.train_percentage,
            validation_percentage=(
                args.validation_percentage
            ),
        )

        assignments.append(
            {
                "patient_id": patient_id,
                "split": split,
                "context_path": str(context_path),
            }
        )

        counts[split] += 1

    output = {
        "schema_version": "1.0.0",
        "strategy": "sha256_patient_id",
        "seed": args.seed,
        "percentages": {
            "train": args.train_percentage,
            "validation": (
                args.validation_percentage
            ),
            "test": (
                100
                - args.train_percentage
                - args.validation_percentage
            ),
        },
        "counts": counts,
        "patients": assignments,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Patients assigned: {len(assignments)}")
    print(f"Train: {counts['train']}")
    print(f"Validation: {counts['validation']}")
    print(f"Test: {counts['test']}")


if __name__ == "__main__":
    main()
